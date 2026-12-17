"""
DRAFT NAMES: each night's raccoons, grouped and given a suggested name that waits for a person.

The nightly batch runs this after the embeddings. It splits the night into animals, links them to
the last few nights where the evidence allows, and writes one CARD per animal with a suggested name
("Family 3 mom", or a name already confirmed on a linked night). The dashboard's /drafts page shows
the cards. Nothing here is an identity until somebody presses Confirm:

  * Drafts live in a sidecar, draft_names.db, beside the database. The nightly run opens
    backyard.db READ-ONLY, so a draft cannot leak into templates, the eval or the cast.
  * Confirm stamps individual_source='human' on the crops of the sightings left TICKED, and on no
    others: a cluster can hold two animals, so the unit a person vouches for is one sighting they
    can see a photo of. Undo puts back exactly what was there.

HOW FAR EACH SIGNAL GOES (measured 2026-12-17, pooled clusters of 10+ crops). Yard-camera pairs
KNOWN to differ, because they shared a frame, still pass a cosine of 0.50 in 31% of cases, 0.65 in
9% and 0.70 in 2%. On the old camera's named animals the AUC was 0.75 within a night, 0.78 one
night apart and 0.50 at two to three. Similarity also follows the SPOT in the yard (two animals on
the same stretch of wall look alike), so a link also needs three of: company kept, headcount, size
role, arrival time; and a clear lead over the runner-up. Checked by running the linker against
nights 8+ apart, where links are mostly accidents: per 100 cards, 3.3 links to the night before
against 0.6 accidental, but only ~1.4 against 0.6 at two or three nights, so those are marked WEAK.
With two cues instead of three, the extra links were mostly accidents (3.3 against 2.2). Nothing
links more than MAX_GAP nights back; only a confirmed name travels further, one link at a time.

  python draftnames.py --nightly             # the batch's step: every finished night not done yet
  python draftnames.py --night 2026-12-10    # one night
  python draftnames.py --night 2026-12-10 --redo      # again, unless a person has decided a card
  python draftnames.py --hint 481546 Scar --note "dark patch under the nose"
  python draftnames.py --grade               # how often the suggestions were right

`--db` and `--sidecar` point it elsewhere. CPU only.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path

import config
import db

# numpy and individuals are imported inside the analysis functions: web.py imports this module and
# its import path stays numpy-free.

SPECIES = "raccoon"
MODEL = "megadescriptor-l-384"
MIN_CONF = 0.3
MIN_COVERAGE = 0.9      # share of a night's >= 0.5 crops that must be embedded before it is drafted
BACKFILL_NIGHTS = 21    # how far back --nightly looks for nights it has not done

VISIT_SIM = 0.60        # tracklets of one visit -> one animal
NIGHT_SIM = 0.70        # the same animal in another visit that night (2% of known-different pairs)
MIN_TRACK = 3           # crops in a sighting before it is shown, or can be stamped
MIN_CARD = 12           # crops in an animal before it gets a card
MAX_PIECES = 24         # sightings on one card; any beyond this are never stamped

PARTY_FRAMES = 3        # frames shared before two animals count as company
PARTY_SHARE = 0.25      # ... and that share of the scarcer one's frames
PARTY_ARRIVE_S = 600    # ... and first seen within this of each other
SMALL = 0.80            # in-frame size against the largest animal standing level with it
SIZE_FRAMES = 5

MAX_GAP = 3             # nights
LINK_SIM = 0.70
LINK_CUES = 3           # of company, headcount, role, arrival
LINK_MARGIN = 0.03
COMPANY_SIM = 0.50
ARRIVE_MIN = 60
ROLE_SIM = 0.45         # a linked family's larger animal is taken for its mom down to here

SIDECAR_SCHEMA = """
CREATE TABLE IF NOT EXISTS nights (
    source  TEXT NOT NULL, night TEXT NOT NULL, made_at TEXT NOT NULL, cards INTEGER NOT NULL,
    PRIMARY KEY (source, night)
);
CREATE TABLE IF NOT EXISTS cards (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source     TEXT NOT NULL,
    night      TEXT NOT NULL,       -- the evening's date; a night runs noon to noon
    group_no   INTEGER NOT NULL,    -- the family/group, carried across linked nights
    role       TEXT NOT NULL,       -- 'mom' | 'kit' | 'adult' | 'solo'
    handle     TEXT NOT NULL,       -- the generated draft name
    data       TEXT NOT NULL,       -- JSON: pieces, face, sizes, company
    proto      BLOB NOT NULL,       -- float32, L2-normalized
    linked_to  INTEGER,             -- an earlier night's card
    link       TEXT,                -- JSON: {sim, gap, cues, weak}
    hint       TEXT,                -- a name somebody thinks it might be
    hint_note  TEXT,
    status     TEXT NOT NULL DEFAULT 'draft',   -- 'draft' | 'confirmed' | 'dismissed'
    name       TEXT,                -- what the person confirmed
    suggested  TEXT,                -- JSON: the suggestion on screen when they decided
    stamped    TEXT,                -- JSON [[detection_id, *the four old label columns], ...]
    decided_at TEXT,
    decided_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_cards_night ON cards(source, night);
CREATE TABLE IF NOT EXISTS hints (
    detection_id INTEGER PRIMARY KEY, name TEXT NOT NULL, note TEXT
);
"""


def sidecar_path(db_path) -> Path:
    return Path(db_path).with_name("draft_names.db")


def open_sidecar(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.executescript(SIDECAR_SCHEMA)
    return conn


def _bounds(night: str) -> tuple:
    d = date.fromisoformat(night)
    return f"{d}T12", f"{d + timedelta(days=1)}T12"


# ---------------------------------------------------------------------------
# One night -> animals -> parties
# ---------------------------------------------------------------------------

def load_night(conn, source: str, night: str) -> list:
    return conn.execute(
        """SELECT d.id, d.timestamp, d.visit_id, d.confidence, d.crop_quality, d.bbox_x1, d.bbox_y1,
                  d.bbox_x2, d.bbox_y2, d.frame_h, d.crop_path, d.stream_crop_path, e.embedding
           FROM detections d LEFT JOIN detection_embeddings e
             ON e.detection_id = d.id AND e.model = ?
           WHERE d.timestamp >= ? AND d.timestamp < ? AND d.source = ? AND d.species = ?
             AND d.suppressed_at IS NULL AND d.confidence >= ? AND d.crop_path IS NOT NULL""",
        (MODEL, *_bounds(night), source, SPECIES, MIN_CONF)).fetchall()


def coverage(rows) -> float:
    good = [r for r in rows if r["confidence"] >= 0.5]
    return sum(r["embedding"] is not None for r in good) / len(good) if good else 1.0


def _pooled(vectors, weights):
    import numpy as np
    v = np.average(np.stack(vectors), axis=0, weights=weights)
    return (v / (np.linalg.norm(v) or 1.0)).astype(np.float32)


def _cluster(protos, cannot, sim) -> list:
    """Index groups from constrained average linkage."""
    import numpy as np

    import reidutil
    P = np.stack(protos)
    groups = defaultdict(list)
    for i, lab in enumerate(reidutil.cluster_cosine_constrained(1.0 - P @ P.T, 1.0 - sim, cannot)):
        groups[int(lab)].append(i)
    return list(groups.values())


def find_animals(rows) -> list:
    """The night's animals: tracklets joined within a visit, then across visits. Two animals seen
    in one frame never join, at either step."""
    import numpy as np

    import reidutil
    from individuals import prototype, still_tracklets
    byid = {r["id"]: r for r in rows}
    visits = defaultdict(list)
    for r in rows:
        visits[r["visit_id"]].append(
            (r["id"], r["timestamp"], (r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"])))
    parts = []
    for members in visits.values():
        tracks, cannot = still_tracklets(members)
        keep, protos = [], []
        for ti, ids in enumerate(tracks):
            vec = [i for i in ids if byid[i]["embedding"] is not None]
            if len(ids) < MIN_TRACK or not vec:
                continue
            keep.append(ti)
            protos.append(prototype(
                np.stack([reidutil.decode_vector(byid[i]["embedding"]) for i in vec]),
                [byid[i]["crop_quality"] for i in vec], 8))
        if not keep:
            continue
        pos = {t: k for k, t in enumerate(keep)}
        cn = [(pos[a], pos[b]) for a, b in cannot if a in pos and b in pos]
        for g in _cluster(protos, cn, VISIT_SIM):
            tr = [tracks[keep[k]] for k in g]
            parts.append({"tracks": tr,
                          "proto": _pooled([protos[k] for k in g], [len(t) for t in tr]),
                          "frames": {byid[i]["timestamp"] for t in tr for i in t}})
    if not parts:
        return []
    cn = [(a, b) for a, b in combinations(range(len(parts)), 2)
          if parts[a]["frames"] & parts[b]["frames"]]
    out = []
    for g in _cluster([p["proto"] for p in parts], cn, NIGHT_SIM):
        tracks = sorted((t for k in g for t in parts[k]["tracks"]), key=len, reverse=True)
        tracks = tracks[:MAX_PIECES]
        ids = [i for t in tracks for i in t]
        if len(ids) < MIN_CARD:
            continue
        out.append({"tracks": tracks, "ids": ids,
                    "proto": _pooled([parts[k]["proto"] for k in g],
                                     [sum(map(len, parts[k]["tracks"])) for k in g]),
                    "frames": {byid[i]["timestamp"] for i in ids},
                    "t0": min(byid[i]["timestamp"] for i in ids),
                    "t1": max(byid[i]["timestamp"] for i in ids)})
    return out


def in_frame_sizes(members, byid) -> dict:
    """{member index: median size against the largest animal level with it}. Only animals whose
    feet are within a tenth of the frame's height are compared, so distance from the camera does
    not pass for body size."""
    from statistics import median
    frames = defaultdict(list)
    for m, a in enumerate(members):
        for i in a["ids"]:
            r = byid[i]
            frames[r["timestamp"]].append(
                (m, ((r["bbox_x2"] - r["bbox_x1"]) * (r["bbox_y2"] - r["bbox_y1"])) ** 0.5,
                 r["bbox_y2"], r["frame_h"] or 1))
    rel = defaultdict(list)
    for seen in frames.values():
        for m, size, foot, h in seen:
            level = [s for m2, s, f2, _ in seen if m2 != m and abs(f2 - foot) <= 0.1 * h]
            if level:
                rel[m].append(size / max(level + [size]))
    return {m: round(median(v), 2) for m, v in rel.items() if len(v) >= SIZE_FRAMES}


def find_parties(animals, byid) -> list:
    """Animals that arrived together and kept company, with a headcount and a role for each."""
    parent = list(range(len(animals)))

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in combinations(range(len(animals)), 2):
        fa, fb = animals[a]["frames"], animals[b]["frames"]
        shared = len(fa & fb)
        apart = abs((datetime.fromisoformat(animals[a]["t0"])
                     - datetime.fromisoformat(animals[b]["t0"])).total_seconds())
        if (shared >= PARTY_FRAMES and shared / min(len(fa), len(fb)) >= PARTY_SHARE
                and apart <= PARTY_ARRIVE_S):
            parent[root(a)] = root(b)
    groups = defaultdict(list)
    for i in range(len(animals)):
        groups[root(i)].append(i)
    out = []
    for idx in groups.values():
        members = [animals[i] for i in idx]
        per_frame = Counter(t for a in members for t in a["frames"])
        head = max([k for k in set(per_frame.values())
                    if sum(v >= k for v in per_frame.values()) >= PARTY_FRAMES] or [1])
        sizes = in_frame_sizes(members, byid)
        small = {m for m, s in sizes.items() if s < SMALL}
        big = [m for m in sizes if m not in small]
        mom = max(big, key=lambda m: (sizes[m], len(members[m]["ids"]))) if small and big else None
        for m, a in enumerate(members):
            a["size"] = sizes.get(m)
            a["role"] = ("solo" if len(members) == 1 else "mom" if m == mom
                         else "kit" if m in small and mom is not None else "adult")
        out.append({"members": idx, "headcount": head, "family": mom is not None,
                    "t0": min(a["t0"] for a in members)})
    return sorted(out, key=lambda p: p["t0"])


# ---------------------------------------------------------------------------
# Linking to earlier nights
# ---------------------------------------------------------------------------

def _clock(ts: str) -> int:
    t = datetime.fromisoformat(ts)
    return ((t.hour - 12) % 24) * 60 + t.minute      # minutes past noon: a night never wraps


def link_animals(animals, parties, earlier, night: str) -> dict:
    """{animal index: (earlier card, {sim, gap, cues, weak})}. `earlier` = cards of the last
    MAX_GAP nights, with `vec`, `group_no`, `role`, `headcount`, `party_t0`. One to one, nearest
    night first, then strongest, so two animals tonight never claim the same card."""
    if not earlier or not animals:
        return {}
    import numpy as np
    S = np.stack([a["proto"] for a in animals]) @ np.stack([c["vec"] for c in earlier]).T
    party_of = {i: p for p in parties for i in p["members"]}
    mates = defaultdict(list)
    for k, c in enumerate(earlier):
        mates[(c["night"], c["group_no"])].append(k)

    def gap_to(k):
        return (date.fromisoformat(night) - date.fromisoformat(earlier[k]["night"])).days

    offers = []
    for i, a in enumerate(animals):
        p = party_of[i]
        for k, c in enumerate(earlier):
            sim, gap = float(S[i, k]), gap_to(k)
            if not 1 <= gap <= MAX_GAP or sim < LINK_SIM:
                continue
            # The lead that matters is over OTHER animals, not over this one on another night.
            rival = max((float(S[i, j]) for j, e in enumerate(earlier) if e["handle"] != c["handle"]),
                        default=0.0)
            if sim - rival < LINK_MARGIN:
                continue
            cues = []
            others = [j for j in mates[(c["night"], c["group_no"])] if j != k]
            if any(S[m, j] >= COMPANY_SIM for m in p["members"] if m != i for j in others):
                cues.append("company")
            if p["headcount"] == c["headcount"]:
                cues.append("headcount")
            if a["role"] == c["role"]:
                cues.append("role")
            if abs(_clock(p["t0"]) - _clock(c["party_t0"])) <= ARRIVE_MIN:
                cues.append("arrival")
            if len(cues) >= LINK_CUES:
                offers.append((gap, -sim, i, k, cues))
    links, used = {}, set()
    for gap, neg, i, k, cues in sorted(offers):
        if i not in links and k not in used:
            links[i] = (earlier[k],
                        {"sim": round(-neg, 2), "gap": gap, "cues": cues, "weak": gap > 1})
            used.add(k)
    # A family recognised by one member brings its mom along, if she does not look like a stranger.
    for p in parties:
        if not p["family"]:
            continue
        home = Counter((links[i][0]["night"], links[i][0]["group_no"])
                       for i in p["members"] if i in links)
        mom = next(i for i in p["members"] if animals[i]["role"] == "mom")
        if not home or mom in links:
            continue
        for k in mates[home.most_common(1)[0][0]]:
            if earlier[k]["role"] == "mom" and k not in used and S[mom, k] >= ROLE_SIM:
                links[mom] = (earlier[k], {"sim": round(float(S[mom, k]), 2), "gap": gap_to(k),
                                           "cues": ["company", "role"], "weak": True})
                used.add(k)
                break
    return links


def _earlier_cards(side, source: str, night: str) -> list:
    import numpy as np
    first = (date.fromisoformat(night) - timedelta(days=MAX_GAP)).isoformat()
    out = []
    for r in side.execute("SELECT * FROM cards WHERE source = ? AND night >= ? AND night < ? "
                          "AND status != 'dismissed'", (source, first, night)):
        d = json.loads(r["data"])
        out.append({"id": r["id"], "night": r["night"], "group_no": r["group_no"],
                    "role": r["role"], "handle": r["handle"], "headcount": d["headcount"],
                    "party_t0": d["party_t0"], "vec": np.frombuffer(r["proto"], dtype=np.float32)})
    return out


# ---------------------------------------------------------------------------
# Photos
# ---------------------------------------------------------------------------

def face_box(gray):
    """(eye spacing px, [x1, y1, x2, y2]) of a face looking at an infrared camera, or None. Eyeshine
    is two small bright spots, level, each with a halo brighter than the face around it (ratio 1.25+
    on faces, 1.16 or less on leaves, 32 crops checked by eye). Closer than 26 px is mostly glare.
    About 3 in 4 hits are faces: it picks a photo to show, and never feeds an identity."""
    import cv2
    import numpy as np
    h, w = gray.shape
    if h < 90:
        return None
    top = gray[:int(h * 0.7)]
    thr = max(235, int(np.percentile(top, 99.7)))
    n, _lab, st, cen = cv2.connectedComponentsWithStats((top >= thr).astype(np.uint8))
    spots = [(cen[i], st[i, 4]) for i in range(1, n) if 2 <= st[i, 4] <= h * w * 0.0015]
    if len(spots) > 25:         # leaves; the pair search is quadratic
        return None
    best = None
    for (c1, a1), (c2, a2) in combinations(spots, 2):
        dx, dy = abs(c1[0] - c2[0]), abs(c1[1] - c2[1])
        if dx < 26 or dx > w * 0.3 or dy > dx * 0.3 or max(a1, a2) > 3 * min(a1, a2) + 4:
            continue
        cx, cy, half = (c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2, dx * 2.3
        box = [int(max(0, cx - half)), int(max(0, cy - half)),
               int(min(w, cx + half)), int(min(h, cy + half * 1.2))]
        r = max(4, int(dx * 0.3))
        halo = min(np.percentile(
            gray[max(0, int(y) - r):int(y) + r, max(0, int(x) - r):int(x) + r], 30)
            for x, y in (c1, c2))
        ratio = halo / max(float(np.median(gray[box[1]:box[3], box[0]:box[2]])), 1.0)
        if ratio >= 1.2 and (best is None or ratio > best[0]):
            best = (ratio, float(dx), box)
    return best and best[1:]


def _best_face(rows, root: Path) -> dict | None:
    """The largest face among an animal's full-resolution crops (at most 60 read)."""
    import cv2
    best = None
    pool = sorted((r for r in rows if r["stream_crop_path"]),
                  key=lambda r: -(r["crop_quality"] or 0))
    for r in pool[:60]:
        img = cv2.imread(str(root / r["crop_path"].replace("\\", "/")), cv2.IMREAD_GRAYSCALE)
        hit = face_box(img) if img is not None else None
        if hit and (best is None or hit[0] > best["eyes"]):
            best = {"det": r["id"], "eyes": round(hit[0]), "box": hit[1], "w": img.shape[1],
                    "h": img.shape[0], "crop": r["crop_path"].replace("\\", "/")}
    return best


def _pieces(animal, byid) -> list:
    """Each sighting with up to three photos: its first, best and last. A tracklet can slip from one
    animal to another partway, and its two ends are where that shows."""
    out = []
    for ids in animal["tracks"]:
        rep = max((byid[i] for i in ids),
                  key=lambda r: (bool(r["stream_crop_path"]),
                                 r["confidence"] * (r["crop_quality"] or 0)))
        ts = [byid[i]["timestamp"] for i in ids]
        ends = sorted(ids, key=lambda i: byid[i]["timestamp"])
        shown = dict.fromkeys((ends[0], rep["id"], ends[-1]))
        out.append({"ids": [int(i) for i in ids], "t0": min(ts), "t1": max(ts),
                    "crops": [byid[i]["crop_path"].replace("\\", "/") for i in shown]})
    return sorted(out, key=lambda p: p["t0"])


# ---------------------------------------------------------------------------
# Writing a night's cards
# ---------------------------------------------------------------------------

def draft_night(conn, side, source: str, night: str, *, root: Path = config.ROOT,
                redo: bool = False) -> dict:
    """Write one night's cards. Returns {cards, linked} or {skipped: why}."""
    if side.execute("SELECT 1 FROM nights WHERE source = ? AND night = ?",
                    (source, night)).fetchone():
        if not redo:
            return {"skipped": "already drafted"}
        if side.execute("SELECT 1 FROM cards WHERE source = ? AND night = ? AND status != 'draft'",
                        (source, night)).fetchone():
            return {"skipped": "someone has already decided a card on it"}
    rows = load_night(conn, source, night)
    if coverage(rows) < MIN_COVERAGE:
        return {"skipped": f"only {coverage(rows):.0%} of its crops are embedded yet"}
    byid = {r["id"]: r for r in rows}
    animals = find_animals(rows)
    parties = find_parties(animals, byid)
    links = link_animals(animals, parties, _earlier_cards(side, source, night), night)
    hints = {r["detection_id"]: r for r in side.execute("SELECT * FROM hints")}
    next_no = side.execute("SELECT COALESCE(MAX(group_no), 0) + 1 FROM cards").fetchone()[0]
    taken_no, cards = set(), []             # cards: (animal index, row values, data)
    for p in parties:
        homes = Counter(links[i][0]["group_no"] for i in p["members"] if i in links)
        no = next((g for g, _ in homes.most_common() if g not in taken_no), None)
        if no is None:
            no, next_no = next_no, next_no + 1
        taken_no.add(no)
        base = f"{'Family' if p['family'] else 'Group' if len(p['members']) > 1 else 'Solo'} {no}"
        nth = Counter()
        for i in sorted(p["members"], key=lambda i: -len(animals[i]["ids"])):
            a = animals[i]
            nth[a["role"]] += 1
            handle = (links[i][0]["handle"] if i in links else base if a["role"] == "solo"
                      else f"{base} mom" if a["role"] == "mom"
                      else f"{base} {a['role']} {nth[a['role']]}")
            hint = next((hints[d] for d in a["ids"] if d in hints), None)
            data = {"pieces": _pieces(a, byid),
                    "face": _best_face([byid[d] for d in a["ids"]], root),
                    "size": a["size"], "headcount": p["headcount"], "party_t0": p["t0"],
                    "t0": a["t0"], "t1": a["t1"], "family": p["family"],
                    "with": [j for j in range(len(animals))
                             if j != i and a["frames"] & animals[j]["frames"]]}
            cards.append((i, (source, night, no, a["role"], handle, "{}", a["proto"].tobytes(),
                              links[i][0]["id"] if i in links else None,
                              json.dumps(links[i][1]) if i in links else None,
                              hint and hint["name"], hint and hint["note"]), data))
    with side:
        # Later nights may point at the cards a redo replaces.
        side.execute("UPDATE cards SET linked_to = NULL, link = NULL WHERE linked_to IN "
                     "(SELECT id FROM cards WHERE source = ? AND night = ?)", (source, night))
        side.execute("DELETE FROM cards WHERE source = ? AND night = ?", (source, night))
        ids = {i: side.execute(
            "INSERT INTO cards (source, night, group_no, role, handle, data, proto, linked_to, "
            "link, hint, hint_note) VALUES (?,?,?,?,?,?,?,?,?,?,?)", vals).lastrowid
            for i, vals, _ in cards}
        for i, _, data in cards:    # company by card id, known only once every card has one
            data["with"] = [ids[j] for j in data["with"]]
            side.execute("UPDATE cards SET data = ? WHERE id = ?", (json.dumps(data), ids[i]))
        side.execute("INSERT OR REPLACE INTO nights VALUES (?,?,?,?)",
                     (source, night, db.now_local_iso(), len(cards)))
    return {"cards": len(cards), "linked": len(links)}


def nightly(conn, side, *, now: datetime | None = None, root: Path = config.ROOT) -> int:
    """Every finished night in the window not yet drafted, oldest first so links can form."""
    now = now or datetime.now()
    last = (now - timedelta(hours=12)).date() - timedelta(days=1)
    made = 0
    for back in range(BACKFILL_NIGHTS - 1, -1, -1):
        night = (last - timedelta(days=back)).isoformat()
        sources = [r[0] for r in conn.execute(
            "SELECT DISTINCT source FROM detections WHERE timestamp >= ? AND timestamp < ?",
            _bounds(night))]
        for source in sorted(sources):
            res = draft_night(conn, side, source, night, root=root)
            if res.get("skipped") != "already drafted":
                print(f"[drafts] {night} {source}: " + (
                    f"skipped, {res['skipped']}" if "skipped" in res
                    else f"{res['cards']} cards, {res['linked']} linked to an earlier night"))
                made += res.get("cards", 0)
    return made


# ---------------------------------------------------------------------------
# Suggestions, worked out on read so one confirmation reaches every linked draft at once
# ---------------------------------------------------------------------------

def _placeholder(card) -> dict:
    return {"name": card["handle"], "basis": "draft", "via": None, "hops": 0, "weak": False}


def suggestions(side) -> dict:
    """{card id: {name, basis, via, hops, weak}} for every draft. basis: 'confirmed' (a linked card
    has a confirmed name), 'hint' (somebody's hunch), 'draft' (the generated handle). weak: some
    link on the way there is."""
    cards = {r["id"]: r for r in side.execute(
        "SELECT id, night, handle, linked_to, link, hint, status, name, data FROM cards")}
    near = defaultdict(dict)        # card -> {linked card: is that link weak}
    for c in cards.values():
        if c["linked_to"] in cards:
            near[c["id"]][c["linked_to"]] = near[c["linked_to"]][c["id"]] = \
                json.loads(c["link"])["weak"]
    found = {}
    for cid, c in cards.items():
        if c["status"] != "draft":
            continue
        weak, ring, hops, hint, hit = {cid: False}, [cid], 0, None, None     # weak: path so far
        while ring and not hit:
            for x in ring:
                if cards[x]["hint"] and hint is None:
                    hint = {"name": cards[x]["hint"], "basis": "hint", "via": cards[x]["night"],
                            "hops": hops, "weak": weak[x]}
            step = {}
            for x in ring:
                for y, w in near[x].items():
                    if y not in weak and cards[y]["status"] != "dismissed":
                        step[y] = step.get(y, True) and (weak[x] or w)
            weak.update(step)
            ring = sorted(step)
            hops += 1
            named = [y for y in ring if cards[y]["status"] == "confirmed"]
            if len({cards[y]["name"] for y in named}) == 1:
                hit = {"name": cards[named[0]]["name"], "basis": "confirmed",
                       "via": cards[named[0]]["night"], "hops": hops,
                       "weak": all(weak[y] for y in named)}
            elif named:             # two names at the same distance: the links disagree
                break
        found[cid] = hit or hint or _placeholder(c)
    # Two animals in one frame are not both Stan: the nearer link keeps the name.
    used = defaultdict(set)
    for c in cards.values():
        if c["status"] == "confirmed":
            used[c["name"].casefold()].add(c["id"])
    for cid in sorted(found, key=lambda i: (found[i]["basis"] != "confirmed", found[i]["hops"], i)):
        s = found[cid]
        if s["basis"] == "draft":
            continue
        key = s["name"].casefold()
        if used[key] & set(json.loads(cards[cid]["data"])["with"]):
            found[cid] = _placeholder(cards[cid])
        else:
            used[key].add(cid)
    return found


def payload(side_path, night: str | None = None) -> dict:
    """What /drafts shows: the list of nights, and one night's cards in party order."""
    if not Path(side_path).exists():
        return {"nights": [], "night": None, "cards": [], "names": []}
    side = open_sidecar(side_path)
    try:
        nights = [dict(r) for r in side.execute(
            "SELECT n.night, COUNT(c.id) cards, COALESCE(SUM(c.status = 'draft'), 0) open "
            "FROM nights n LEFT JOIN cards c ON c.source = n.source AND c.night = n.night "
            "GROUP BY n.night ORDER BY n.night DESC")]
        if night not in {n["night"] for n in nights}:
            night = next((n["night"] for n in nights if n["open"]),
                         nights[0]["night"] if nights else None)
        sugg = suggestions(side)
        cards = []
        for r in side.execute("SELECT c.*, e.night AS link_night FROM cards c "
                              "LEFT JOIN cards e ON e.id = c.linked_to "
                              "WHERE c.night = ? ORDER BY c.source, c.group_no, c.id", (night,)):
            d = json.loads(r["data"])
            d["pieces"] = [{"t0": p["t0"], "t1": p["t1"], "crops": p["crops"], "n": len(p["ids"])}
                           for p in d["pieces"]]
            d.pop("with")
            cards.append({**d, "id": r["id"], "source": r["source"], "group": r["group_no"],
                          "role": r["role"], "handle": r["handle"], "status": r["status"],
                          "name": r["name"], "hint_note": r["hint_note"],
                          "link": json.loads(r["link"]) if r["link"] else None,
                          "link_night": r["link_night"], "suggestion": sugg.get(r["id"])})
        names = [r[0] for r in side.execute(
            "SELECT DISTINCT name FROM cards WHERE status = 'confirmed' ORDER BY name")]
        return {"nights": nights, "night": night, "cards": cards, "names": names}
    finally:
        side.close()


# ---------------------------------------------------------------------------
# A person decides
# ---------------------------------------------------------------------------

class Refused(ValueError):
    """The decision cannot be applied; the message is for the person who made it."""


def confirm(conn, side, card_id: int, name: str, pieces, *, by: str | None = None) -> dict:
    """Make `name` the real identity of the ticked `pieces` (indexes into the card's sightings).
    Crops a person already named are never overwritten, and crops since corrected to another
    species are left alone."""
    name = " ".join(str(name or "").split())
    if not name:
        raise Refused("a name is needed")
    side.execute("BEGIN IMMEDIATE")      # two browsers, one card: the second sees the first's answer
    try:
        card = side.execute("SELECT * FROM cards WHERE id = ?", (int(card_id),)).fetchone()
        if card is None:
            raise Refused("that card is gone; reload the page")
        if card["status"] != "draft":
            raise Refused(f"already {card['status']}; undo it first")
        data = json.loads(card["data"])
        picked = sorted({int(p) for p in pieces or []})
        if not picked or picked[0] < 0 or picked[-1] >= len(data["pieces"]):
            raise Refused("tick at least one sighting")
        for w in [] if db.is_group_label(name) else data["with"]:
            o = side.execute("SELECT name, handle FROM cards WHERE id = ? AND status = 'confirmed'",
                             (w,)).fetchone()
            if o and o["name"].casefold() == name.casefold():
                raise Refused(f"{o['name']} is already confirmed on {o['handle']}, which was in "
                              f"the same frame as this one")
        suggested = {**suggestions(side)[card["id"]], "dropped": len(data["pieces"]) - len(picked)}
        ids = [i for p in picked for i in data["pieces"][p]["ids"]]
        conn.execute("BEGIN IMMEDIATE")
        try:
            old = []
            for k in range(0, len(ids), 500):
                part = ids[k:k + 500]
                old += conn.execute(
                    "SELECT id, individual_id, individual_source, labelled_at, labeled_by "
                    "FROM detections WHERE species = ? "
                    f"AND id IN ({','.join('?' * len(part))})", [SPECIES] + part).fetchall()
            free = [tuple(r) for r in old if r[2] != "human"]
            kept = Counter(r[1] or "left unnamed" for r in old
                           if r[2] == "human" and (r[1] or "").casefold() != name.casefold())
            if not free:
                raise Refused("every ticked crop was already decided elsewhere"
                              + (f" ({', '.join(kept)})" if kept else ""))
            at = db.now_local_iso()
            conn.executemany("UPDATE detections SET individual_id = ?, individual_source = 'human', "
                             "labelled_at = ?, labeled_by = ? WHERE id = ?",
                             [(name, at, by, r[0]) for r in free])
            side.execute("UPDATE cards SET status = 'confirmed', name = ?, suggested = ?, "
                         "stamped = ?, decided_at = ?, decided_by = ? WHERE id = ?",
                         (name, json.dumps(suggested), json.dumps(free), at, by, card["id"]))
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        side.commit()
    except BaseException:
        side.rollback()
        raise
    return {"stamped": len(free), "kept": dict(kept), "name": name}


def dismiss(side, card_id: int, *, by: str | None = None) -> None:
    """Not one animal, or not worth naming. Writes nothing to backyard.db; nothing links to it."""
    with side:
        n = side.execute("UPDATE cards SET status = 'dismissed', decided_at = ?, decided_by = ? "
                         "WHERE id = ? AND status = 'draft'",
                         (db.now_local_iso(), by, int(card_id))).rowcount
    if not n:
        raise Refused("that card is no longer a draft; reload the page")


def undo(conn, side, card_id: int) -> int:
    """Back to a draft. Restores each crop this card stamped, unless it was renamed since."""
    card = side.execute("SELECT * FROM cards WHERE id = ?", (int(card_id),)).fetchone()
    if card is None or card["status"] == "draft":
        raise Refused("nothing to undo")
    n = 0
    if card["status"] == "confirmed":
        with conn:
            for i, *old in json.loads(card["stamped"]):
                n += conn.execute(
                    "UPDATE detections SET individual_id = ?, individual_source = ?, "
                    "labelled_at = ?, labeled_by = ? "
                    "WHERE id = ? AND individual_source = 'human' AND individual_id = ?",
                    (*old, i, card["name"])).rowcount
    with side:
        side.execute("UPDATE cards SET status = 'draft', name = NULL, suggested = NULL, "
                     "stamped = NULL, decided_at = NULL, decided_by = NULL WHERE id = ?",
                     (card["id"],))
    return n


def add_hint(side, detection_id: int, name: str, note: str | None = None) -> int:
    """Suggest `name` for whichever card holds this crop, now or when it is drafted. Returns how
    many cards already hold it."""
    n = 0
    with side:
        side.execute("INSERT OR REPLACE INTO hints VALUES (?,?,?)", (int(detection_id), name, note))
        for r in side.execute("SELECT id, data FROM cards").fetchall():
            if any(int(detection_id) in p["ids"] for p in json.loads(r["data"])["pieces"]):
                n += side.execute("UPDATE cards SET hint = ?, hint_note = ? WHERE id = ?",
                                  (name, note, r["id"])).rowcount
    return n


def grade(side) -> dict:
    """Suggestions against what people decided: the only honest accuracy this camera has."""
    out = {"decided": 0, "dismissed": 0, "with_dropped_sightings": 0,
           "right": Counter(), "total": Counter()}
    for r in side.execute("SELECT status, name, suggested FROM cards WHERE status != 'draft'"):
        out["decided"] += 1
        if r["status"] == "dismissed":
            out["dismissed"] += 1
            continue
        s = json.loads(r["suggested"])
        out["with_dropped_sightings"] += bool(s["dropped"])
        if s["basis"] != "draft":       # a generated handle is a placeholder, not a claim
            key = "hint" if s["basis"] == "hint" else "weak link" if s["weak"] else "link"
            out["total"][key] += 1
            out["right"][key] += s["name"].casefold() == r["name"].casefold()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Nightly draft names that wait for a person.")
    ap.add_argument("--nightly", action="store_true", help="draft every finished night not done yet")
    ap.add_argument("--night", help="draft one night (the evening's date, YYYY-MM-DD)")
    ap.add_argument("--redo", action="store_true", help="with --night: replace its undecided cards")
    ap.add_argument("--hint", nargs=2, metavar=("DETECTION", "NAME"))
    ap.add_argument("--note", help="with --hint: why")
    ap.add_argument("--grade", action="store_true", help="suggestions against what people decided")
    ap.add_argument("--db", type=Path, default=config.CONFIG.db_path)
    ap.add_argument("--sidecar", type=Path, help="default: draft_names.db beside the database")
    args = ap.parse_args(argv)
    if not (args.nightly or args.night or args.hint or args.grade):
        ap.print_help()
        return 2
    conn = db.connect_readonly(args.db)
    if conn is None:
        print(f"[drafts] no database at {args.db}")
        return 1
    side = open_sidecar(args.sidecar or sidecar_path(args.db))
    try:
        root = Path(args.db).resolve().parent
        if args.hint:
            n = add_hint(side, int(args.hint[0]), args.hint[1], args.note)
            print(f"[drafts] hint saved; {n} card(s) hold that crop now")
        if args.nightly:
            print(f"[drafts] {nightly(conn, side, root=root)} new card(s)")
        elif args.night:
            for (source,) in conn.execute("SELECT DISTINCT source FROM detections "
                                          "WHERE timestamp >= ? AND timestamp < ?",
                                          _bounds(args.night)).fetchall():
                print(f"[drafts] {args.night} {source}:",
                      draft_night(conn, side, source, args.night, root=root, redo=args.redo))
        if args.grade:
            g = grade(side)
            print(f"[drafts] {g['decided']} decided, {g['dismissed']} dismissed, "
                  f"{g['with_dropped_sightings']} confirmed with sightings unticked")
            for k in sorted(g["total"]):
                print(f"  {k}: suggested name kept {g['right'][k]}/{g['total'][k]}")
        return 0
    finally:
        side.close()
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
