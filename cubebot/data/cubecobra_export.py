"""Cube Cobra public data export (s3://cubecobra-public/export/).

Layout (see https://github.com/dekkerglen/CubeCobraML README):

    indexToOracleMap.json    {"<idx>": "<oracle id>"}  card index space of the export
    simpleCardDict.json      {"<oracle id>": {name, elo, type, cmc, image}}
    cubes.json               [{id, name, owner, card_count, cards: [idx...], ...}]
    picks/{n}.json           [{draft, date, cube, cubeCards, owner, pack, picked, pool, ...}]
    cubeInstances/{n}.json   [[idx...]]  cube snapshot per draft; pick.cubeCards indexes it
    decks/{n}.json           [{id (= draft id), cube, owner, date, mainboard, sideboard, basics}]

Batches are numbered 0..N-1 and picks/cubeInstances/decks share batch numbers.
The picks folder is ~136 GB, so we never keep it: ``scan_batches`` streams each
batch, folds it into a small per-batch summary (resumable JSONL), and keeps only
picks from target cubes (e.g. LSVCube) in a JSONL extract.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from cubebot.config import USER_AGENT

EXPORT_BUCKET = "https://cubecobra-public.s3.amazonaws.com"
EXPORT_PREFIX = "export/"
MODEL_PREFIX = "model/"


# ---------------------------------------------------------------- reading

def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iter_picks(paths: Iterable[Path]) -> Iterator[dict]:
    """Yield pick records batch by batch (one batch file in memory at a time)."""
    for p in paths:
        yield from load_json(p)


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def has_full_pack(pick: dict) -> bool:
    """True when the pick logs the pack it was taken from (non-empty, contains the pick)."""
    pack = pick.get("pack") or []
    return bool(pack) and pick.get("picked") in pack


def canonical_card_dict(simple: dict[str, dict], carddict: dict[str, dict] | None) -> dict[str, dict]:
    """simpleCardDict with real card names.

    simpleCardDict sometimes names an oracle after a flavor-name printing
    ("Balin's Tomb" for Ancient Tomb, "Yojimbo" for Solitude) or a back face
    ("Reflection of Kiki-Jiki"). carddict.json (s3://cubecobra-public/cards/, one
    entry per printing and face) flags these with ``hasFlavorName`` / ``isExtra``
    (back faces); take the first English front-face, non-flavor name.
    """
    if not carddict:
        return simple
    names: dict[str, str] = {}
    for c in carddict.values():
        o = c.get("oracle_id")
        if (o and o not in names and not c.get("hasFlavorName") and not c.get("isExtra")
                and c.get("language", "en") == "en"):
            names[o] = c.get("name")
    return {o: {**v, "name": names.get(o) or v.get("name")} for o, v in simple.items()}


def index_to_oracle(path: Path) -> list[str]:
    raw = load_json(path)
    return [raw[str(i)] for i in range(len(raw))]


# ---------------------------------------------------------------- per-batch summary

@dataclass
class BatchSummary:
    batch: int
    picks: int = 0
    full_pack_picks: int = 0
    drafts: int = 0
    picks_by_cube: Counter = field(default_factory=Counter)
    drafts_by_cube: Counter = field(default_factory=Counter)
    min_date: int | None = None
    max_date: int | None = None

    def to_json(self) -> dict:
        return {
            "batch": self.batch,
            "picks": self.picks,
            "full_pack_picks": self.full_pack_picks,
            "drafts": self.drafts,
            "picks_by_cube": dict(self.picks_by_cube),
            "drafts_by_cube": dict(self.drafts_by_cube),
            "min_date": self.min_date,
            "max_date": self.max_date,
        }


def summarize_picks(batch: int, picks: Iterable[dict], targets: set[str]) -> tuple[BatchSummary, list[dict]]:
    """Fold one batch of picks into a summary; return target-cube picks verbatim."""
    s = BatchSummary(batch)
    drafts: dict[str, str] = {}
    keep: list[dict] = []
    for p in picks:
        s.picks += 1
        s.full_pack_picks += has_full_pack(p)
        cube = p.get("cube") or "_nocube"
        s.picks_by_cube[cube] += 1
        did = p.get("draft") or f"{p.get('owner')}::{cube}::{p.get('cubeCards')}"
        drafts.setdefault(did, cube)
        d = p.get("date")
        if isinstance(d, (int, float)):
            s.min_date = d if s.min_date is None else min(s.min_date, d)
            s.max_date = d if s.max_date is None else max(s.max_date, d)
        if cube in targets:
            keep.append({**p, "batch": batch})
    s.drafts = len(drafts)
    s.drafts_by_cube = Counter(drafts.values())
    return s, keep


@dataclass
class ExportCounts:
    batches: int = 0
    picks: int = 0
    full_pack_picks: int = 0
    drafts: int = 0
    picks_by_cube: Counter = field(default_factory=Counter)
    drafts_by_cube: Counter = field(default_factory=Counter)
    min_date: int | None = None
    max_date: int | None = None

    def add(self, b: dict) -> None:
        self.batches += 1
        self.picks += b["picks"]
        self.full_pack_picks += b["full_pack_picks"]
        self.drafts += b["drafts"]
        self.picks_by_cube.update(b["picks_by_cube"])
        self.drafts_by_cube.update(b["drafts_by_cube"])
        for k, fn in (("min_date", min), ("max_date", max)):
            v = b.get(k)
            if v is not None:
                cur = getattr(self, k)
                setattr(self, k, v if cur is None else fn(cur, v))


def aggregate(summaries: Iterable[dict]) -> ExportCounts:
    out = ExportCounts()
    seen: set[int] = set()
    for b in summaries:
        if b["batch"] in seen:  # resumed scans may append a batch twice
            continue
        seen.add(b["batch"])
        out.add(b)
    return out


def target_pick_stats(picks: Iterable[dict]) -> dict:
    """Counts for an extracted target-cube pick set."""
    n = full = 0
    drafts: Counter = Counter()
    for p in picks:
        n += 1
        full += has_full_pack(p)
        drafts[p.get("draft")] += 1
    return {
        "picks": n,
        "full_pack_picks": full,
        "drafts": len(drafts),
        "picks_per_draft": dict(sorted(Counter(drafts.values()).most_common(10))),
    }


# ---------------------------------------------------------------- S3 access

def _get(url: str, timeout: float = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_keys(prefix: str) -> list[tuple[str, int]]:
    """List (key, size) under a prefix of the public bucket."""
    out: list[tuple[str, int]] = []
    token = None
    while True:
        url = f"{EXPORT_BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        xml = _get(url).decode()
        out += [(k, int(s)) for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml, re.S)]
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml)
        if not m:
            return out
        token = m.group(1)


def batch_numbers(keys: Iterable[tuple[str, int]], folder: str) -> list[int]:
    pat = re.compile(rf"^{re.escape(EXPORT_PREFIX)}{folder}/(\d+)\.json$")
    return sorted(int(m.group(1)) for k, _ in keys if (m := pat.match(k)))


def _scan_one(batch: int, targets: tuple[str, ...]) -> tuple[dict, list[dict]]:
    data = _get(f"{EXPORT_BUCKET}/{EXPORT_PREFIX}picks/{batch}.json")
    picks = json.loads(data)
    del data
    s, keep = summarize_picks(batch, picks, set(targets))
    return s.to_json(), keep


def scan_batches(
    out_dir: Path,
    targets: dict[str, str],
    *,
    workers: int = 8,
    limit: int | None = None,
    log=print,
) -> None:
    """Stream every picks batch once. Resumable.

    Writes ``out_dir/pick_batches.jsonl`` (one summary per batch) and
    ``out_dir/picks_<key>.jsonl`` per target cube id.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    summ_path = out_dir / "pick_batches.jsonl"
    done = {b["batch"] for b in iter_jsonl(summ_path)} if summ_path.exists() else set()
    todo = [b for b in batch_numbers(list_keys(EXPORT_PREFIX + "picks/"), "picks") if b not in done]
    if limit is not None:
        todo = todo[:limit]
    log(f"{len(done)} batches already scanned, {len(todo)} to go")
    by_id = {v: k for k, v in targets.items()}
    for k in targets:  # drop target picks of batches whose summary never got written (killed mid-batch)
        tp = out_dir / f"picks_{k}.jsonl"
        if tp.exists():
            kept = [ln for ln in tp.read_text(encoding="utf-8").splitlines() if ln and json.loads(ln)["batch"] in done]
            tp.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
    outs = {k: open(out_dir / f"picks_{k}.jsonl", "a", encoding="utf-8") for k in targets}
    try:
        with ProcessPoolExecutor(workers) as ex, open(summ_path, "a", encoding="utf-8") as summ:
            futs = {ex.submit(_scan_one, b, tuple(by_id)): b for b in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                s, keep = fut.result()
                for p in keep:  # target picks first, so a crash never records a batch without them
                    outs[by_id[p["cube"]]].write(json.dumps(p) + "\n")
                for f in outs.values():
                    f.flush()
                summ.write(json.dumps(s) + "\n")
                summ.flush()
                if i % 50 == 0 or i == len(todo):
                    log(f"  scanned {i}/{len(todo)} batches")
    finally:
        for f in outs.values():
            f.close()


def _fetch_to(key: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_get(f"{EXPORT_BUCKET}/{key}"))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def download_files(prefix: str, dest: Path, *, strip: str, skip_folders: tuple[str, ...] = (),
                   workers: int = 16) -> int:
    """Download every key under ``prefix`` that isn't already present (in parallel). Returns bytes fetched."""
    jobs = []
    for key, size in list_keys(prefix):
        rel = key[len(strip):]
        if any(rel.startswith(f + "/") for f in skip_folders):
            continue
        path = dest / rel
        if not (path.exists() and path.stat().st_size == size):
            jobs.append((key, path, size))
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(_fetch_to, k, p) for k, p, _ in jobs]):
            fut.result()
    return sum(s for *_, s in jobs)


def cube_decks(deck_files: Iterable[Path], cube_id: str, export_oracles: list[str],
               names: dict[str, str]) -> Iterator[dict]:
    """Decks of one cube from export ``decks/{n}.json`` files, mainboard as card-name counts.

    ``names`` maps oracle id -> card name. Basics in the export's separate
    ``basics`` field are not part of the mainboard list and are dropped.
    """
    for path in deck_files:
        for d in load_json(path):
            if d.get("cube") != cube_id:
                continue
            main: dict[str, int] = {}
            unknown = 0
            for i in d.get("mainboard") or []:
                if isinstance(i, int) and 0 <= i < len(export_oracles) and export_oracles[i] in names:
                    n = names[export_oracles[i]]
                    main[n] = main.get(n, 0) + 1
                else:
                    unknown += 1
            yield {"key": d.get("id"), "draft_id": d.get("id"), "cube": cube_id, "owner": d.get("owner"),
                   "date": d.get("date"), "maindeck": main, "unknown_cards": unknown}


def extract_cube_picks(out_dir: Path, key: str, cube_id: str, *, workers: int = 12,
                       max_drafts: int | None = None, log=print) -> Path:
    """Re-stream only the pick batches that contain ``cube_id`` (per pick_batches.jsonl) and keep
    that cube's picks in ``picks_<key>.jsonl``. Resumable: finished batches go to picks_<key>.done.

    ``max_drafts``: for very large cubes, take the batches with the newest picks until they
    hold about that many of the cube's drafts."""
    summ = out_dir / "pick_batches.jsonl"
    rows = [b for b in iter_jsonl(summ) if cube_id in b["picks_by_cube"]]
    if max_drafts:
        rows.sort(key=lambda b: -(b.get("max_date") or 0))
        acc, keep = 0, []
        for b in rows:
            keep.append(b)
            acc += b["drafts_by_cube"].get(cube_id, 0)
            if acc >= max_drafts:
                break
        rows = keep
    batches = sorted(b["batch"] for b in rows)
    out = out_dir / f"picks_{key}.jsonl"
    done_path = out_dir / f"picks_{key}.done"
    done = {int(x) for x in done_path.read_text().split()} if done_path.exists() else set()
    if out.exists():  # drop picks of batches that never got marked done
        kept = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln and json.loads(ln)["batch"] in done]
        out.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
    todo = [b for b in batches if b not in done]
    log(f"{key}: {len(batches)} batches contain the cube, {len(todo)} to scan")
    with ProcessPoolExecutor(workers) as ex, open(out, "a", encoding="utf-8") as f, open(done_path, "a") as dfile:
        futs = {ex.submit(_scan_one, b, (cube_id,)): b for b in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            _, keep = fut.result()
            for p in keep:
                f.write(json.dumps(p) + "\n")
            f.flush()
            dfile.write(f"{futs[fut]}\n")
            dfile.flush()
            if i % 100 == 0 or i == len(todo):
                log(f"  {key}: {i}/{len(todo)} batches")
    return out
