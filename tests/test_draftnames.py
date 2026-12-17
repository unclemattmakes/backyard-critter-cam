"""
DRAFT NAMES -- nightly groups with suggested names, which become labels only when a person says so.

The promise worth pinning is the boundary: drafting writes nothing to backyard.db, confirming
writes exactly the ticked crops, and undo puts them back. After that, the linker's refusals: no
link without a look match, and one animal per name per frame.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

import config
import db
import draftnames as dn
import web

SRC = "yard_ir"


def _vec(*axes):
    """A unit vector: _vec(1) is animal 1; _vec(1, 1, 2) is mostly animal 1."""
    v = np.zeros(1536, dtype=np.float32)
    for a in axes:
        v[a] += 1
    return v / np.linalg.norm(v)


def _seen(conn, night, hour, animals, *, frames=15, visit=1):
    """`animals` = [(vector, x, size)], together in every frame. Returns each one's crop ids."""
    t0 = datetime.fromisoformat(f"{night}T{hour}:00-08:00")
    out = [[] for _ in animals]
    for f in range(frames):
        ts = (t0 + timedelta(seconds=3 * f)).isoformat()
        for k, (vec, x, size) in enumerate(animals):
            i = db.insert_detection(
                conn, timestamp=ts, source=SRC, detection_class="animal", confidence=0.9,
                bbox=(x, 300 - size, x + size, 300), frame_w=640, frame_h=360,
                crop_path=f"crops/{night}_{hour[:2]}_{k}_{f}.jpg", species="raccoon")
            conn.execute("UPDATE detections SET visit_id = ? WHERE id = ?", (visit, i))
            conn.execute("INSERT INTO detection_embeddings (detection_id, model, dim, embedding, "
                         "created_at) VALUES (?,?,?,?,?)", (i, dn.MODEL, 1536, vec.tobytes(), ts))
            out[k].append(i)
    conn.commit()
    return out


@pytest.fixture
def side(db_path):
    s = dn.open_sidecar(dn.sidecar_path(db_path))
    yield s
    s.close()


def _cards(side, night):
    return side.execute("SELECT * FROM cards WHERE night = ? ORDER BY id", (night,)).fetchall()


def _labels(conn):
    return {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT id, individual_id, individual_source FROM detections "
        "WHERE individual_source IS NOT NULL OR individual_id IS NOT NULL")}


FAMILY = [(_vec(1), 50, 120), (_vec(2), 250, 60), (_vec(3), 400, 60)]


def test_a_family_gets_a_mom_and_kits_and_backyard_db_is_only_read(conn, db_path, side):
    _seen(conn, "2026-12-10", "20:00", FAMILY)
    ro = db.connect_readonly(db_path)
    ro.row_factory = sqlite3.Row
    assert dn.draft_night(ro, side, SRC, "2026-12-10") == {"cards": 3, "linked": 0}
    ro.close()
    cards = _cards(side, "2026-12-10")
    assert sorted(c["role"] for c in cards) == ["kit", "kit", "mom"]
    assert {c["handle"] for c in cards} == {"Family 1 mom", "Family 1 kit 1", "Family 1 kit 2"}
    assert all(json.loads(c["data"])["headcount"] == 3 for c in cards)
    assert _labels(conn) == {}


def test_lookalikes_in_one_frame_stay_two_animals(conn, side):
    _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100), (_vec(1), 400, 100)])
    assert dn.draft_night(conn, side, SRC, "2026-12-10")["cards"] == 2


def test_the_next_night_links_on_looks_plus_circumstance(conn, side):
    _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100)])
    _seen(conn, "2026-12-11", "20:20", [(_vec(1, 1, 1, 9), 50, 100)], visit=2)
    dn.draft_night(conn, side, SRC, "2026-12-10")
    assert dn.draft_night(conn, side, SRC, "2026-12-11")["linked"] == 1
    first, then = _cards(side, "2026-12-10")[0], _cards(side, "2026-12-11")[0]
    assert then["linked_to"] == first["id"] and then["handle"] == first["handle"]
    assert json.loads(then["link"])["weak"] is False


@pytest.mark.parametrize("night, hour, vec", [
    ("2026-12-11", "20:00", _vec(2)),       # same routine, different looks
    ("2026-12-12", "03:00", _vec(1)),       # (night of 12-11) same looks, wrong time
    ("2026-12-15", "20:00", _vec(1)),       # too many nights later
])
def test_links_refused(conn, side, night, hour, vec):
    _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100)])
    _seen(conn, night, hour, [(vec, 50, 100)], visit=2)
    dn.draft_night(conn, side, SRC, "2026-12-10")
    later = "2026-12-11" if hour == "03:00" else night
    assert dn.draft_night(conn, side, SRC, later) == {"cards": 1, "linked": 0}


def test_two_nights_back_is_marked_weak_and_so_is_the_name_it_carries(conn, side):
    _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100)])
    _seen(conn, "2026-12-12", "20:00", [(_vec(1), 50, 100)], visit=2)
    dn.draft_night(conn, side, SRC, "2026-12-10")
    dn.draft_night(conn, side, SRC, "2026-12-12")
    dn.confirm(conn, side, _cards(side, "2026-12-10")[0]["id"], "Notch", [0])
    s = dn.suggestions(side)[_cards(side, "2026-12-12")[0]["id"]]
    assert (s["name"], s["basis"], s["weak"]) == ("Notch", "confirmed", True)


def test_confirm_stamps_only_ticked_sightings_and_undo_restores(conn, side):
    """Two sightings on one card. A crop a person named before is never overwritten."""
    a = _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100)])[0]
    b = _seen(conn, "2026-12-10", "22:00", [(_vec(1), 50, 100)], visit=2)[0]
    db.set_individual_bulk(conn, a[:1], "Elliot")
    db.set_individual_bulk(conn, a[1:2], "Stan", source="auto")
    before = _labels(conn)
    dn.draft_night(conn, side, SRC, "2026-12-10")
    card = _cards(side, "2026-12-10")[0]
    assert len(json.loads(card["data"])["pieces"]) == 2
    out = dn.confirm(conn, side, card["id"], "  Notch ", [0], by="matt")
    assert out == {"stamped": len(a) - 1, "kept": {"Elliot": 1}, "name": "Notch"}
    after = _labels(conn)
    assert after[a[0]] == ("Elliot", "human")
    assert {after[i] for i in a[1:]} == {("Notch", "human")} and not set(b) & set(after)
    assert conn.execute("SELECT labeled_by FROM detections WHERE id = ?", (a[2],)).fetchone()[0] == "matt"
    with pytest.raises(dn.Refused):
        dn.confirm(conn, side, card["id"], "Stan", [1])
    assert dn.draft_night(conn, side, SRC, "2026-12-10", redo=True).get("skipped")
    assert dn.grade(side)["with_dropped_sightings"] == 1
    db.set_individual_bulk(conn, a[2:3], "Bandit")         # renamed since: undo leaves it
    assert dn.undo(conn, side, card["id"]) == len(a) - 2
    assert _labels(conn) == {**before, a[2]: ("Bandit", "human")}


def test_one_name_cannot_be_two_animals_in_a_frame(conn, side):
    _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100), (_vec(2), 400, 100)])
    dn.draft_night(conn, side, SRC, "2026-12-10")
    one, two = (c["id"] for c in _cards(side, "2026-12-10"))
    dn.confirm(conn, side, one, "Scar", [0])
    with pytest.raises(dn.Refused, match="same frame"):
        dn.confirm(conn, side, two, "scar", [0])


def test_a_hint_is_a_hunch_that_follows_links_until_dismissed(conn, side):
    ids = _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100)])[0]
    _seen(conn, "2026-12-11", "20:00", [(_vec(1), 50, 100)], visit=2)
    dn.add_hint(side, ids[3], "Scar", "dark patch")
    dn.draft_night(conn, side, SRC, "2026-12-10")
    dn.draft_night(conn, side, SRC, "2026-12-11")
    first, then = _cards(side, "2026-12-10")[0]["id"], _cards(side, "2026-12-11")[0]["id"]
    assert {(s["name"], s["basis"]) for s in dn.suggestions(side).values()} == {("Scar", "hint")}
    dn.dismiss(side, first)
    assert dn.suggestions(side)[then]["basis"] == "draft"
    assert _labels(conn) == {}


def test_nightly_waits_for_embeddings_and_for_the_night_to_end(conn, side):
    _seen(conn, "2026-12-10", "20:00", [(_vec(1), 50, 100)])
    ids = _seen(conn, "2026-12-11", "20:00", [(_vec(1), 50, 100)], visit=2)[0]
    _seen(conn, "2026-12-12", "09:00", [(_vec(1), 50, 100)], visit=3)     # still the 11th's night
    conn.execute("DELETE FROM detection_embeddings WHERE detection_id IN "
                 f"({','.join(map(str, ids))})")
    assert dn.nightly(conn, side, now=datetime(2026, 12, 12, 11)) == 1    # only the 10th is over
    assert dn.nightly(conn, side, now=datetime(2026, 12, 12, 14)) == 0    # the 11th: not embedded
    assert not _cards(side, "2026-12-11")


def test_the_page_confirms_over_http_and_viewers_cannot(conn, db_path, side, monkeypatch):
    _seen(conn, "2026-12-10", "20:00", FAMILY)
    dn.draft_night(conn, side, SRC, "2026-12-10")
    cfg = replace(config.Config(), db_path=db_path, web_host="127.0.0.1", web_port=0)
    server = web.make_server(cfg, {cfg.source: web.FrameBuffer()},
                             {cfg.source: web.CameraControlBridge()})
    base = f"http://127.0.0.1:{server.server_address[1]}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    def call(path, body=None):
        req = urllib.request.Request(
            base + path, data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Origin": base})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert b"Draft names" in call("/drafts")[1]
        page = json.loads(call("/api/drafts")[1])
        assert page["night"] == "2026-12-10" and len(page["cards"]) == 3
        ask = {"card": page["cards"][0]["id"], "name": "Juno", "pieces": [0]}
        # Loopback always operates, so a viewer on the LAN is stood in for at the rule itself.
        with monkeypatch.context() as m:
            m.setattr(web, "_operator_decision", lambda *a: False)
            assert json.loads(call("/api/drafts/confirm", ask)[1])["viewer"] is True
        assert _labels(conn) == {}
        assert call("/api/drafts/confirm", {**ask, "pieces": []})[0] == 409
        assert call("/api/drafts/confirm", {**ask, "card": "x"})[0] == 400
        assert call("/api/drafts/confirm", ask)[0] == 200
        assert set(_labels(conn).values()) == {("Juno", "human")}
        assert call("/api/drafts/undo", ask)[0] == 200
        assert _labels(conn) == {}
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)
