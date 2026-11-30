"""Phase 1 command line.

    python -m cubebot download            # 17Lands Powered Cube draft + game files
    python -m cubebot count               # drafts, picks, games, skill buckets
    python -m cubebot fetch-cubes         # Cube Cobra target lists (LSVCube)
    python -m cubebot overlap             # LSVCube vs the Arena cube card pool
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cubebot import cards, config
from cubebot.data import cubecobra, seventeenlands
from cubebot.data.http import download


def _raw_17l(kind: str) -> Path:
    return config.RAW_DIR / "17lands" / config.SEVENTEEN_LANDS_CUBE.filename(kind)


def cmd_download(args: argparse.Namespace) -> None:
    for kind in ("draft", "game"):
        url = config.SEVENTEEN_LANDS_CUBE.url(kind)
        print(f"downloading {url}")
        path = download(url, _raw_17l(kind), force=args.force)
        print(f"  -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


def cmd_count(args: argparse.Namespace) -> None:
    report = {
        "draft": seventeenlands.count_drafts(_raw_17l("draft")).as_dict(),
        "game": seventeenlands.count_games(_raw_17l("game")).as_dict(),
    }
    _write_report("counts_17lands_cube.json", report)


def cmd_fetch_cubes(args: argparse.Namespace) -> None:
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():
        cube = cubecobra.fetch_cube(cube_id, force=args.force)
        print(f"{key}: {cube_id} -> {len(cubecobra.card_names(cube))} mainboard cards")


def cmd_overlap(args: argparse.Namespace) -> None:
    arena = seventeenlands.card_names(_raw_17l("draft"))
    report = {}
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():
        names = cubecobra.card_names(cubecobra.fetch_cube(cube_id))
        report[key] = cards.overlap(names, arena)
        r = report[key]
        print(f"{cube_id}: {r['shared']}/{r['a_size']} cards also in the Arena cube ({r['share_of_a']:.1%})")
    _write_report("overlap_vs_arena.json", report)


def _write_report(name: str, report: dict) -> None:
    out = config.DERIVED_DIR / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items()}, indent=2)[:4000])
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cubebot")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [
        ("download", cmd_download),
        ("count", cmd_count),
        ("fetch-cubes", cmd_fetch_cubes),
        ("overlap", cmd_overlap),
    ]:
        sp = sub.add_parser(name)
        sp.add_argument("--force", action="store_true", help="re-download even if cached")
        sp.set_defaults(fn=fn)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
