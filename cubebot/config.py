"""Paths and dataset locations shared by every phase."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("CUBEBOT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = Path(os.environ.get("CUBEBOT_DATA", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"

# 17Lands publishes gzipped CSVs under this prefix. The expansion code used for
# the Arena Powered Cube is NOT verified yet: confirm it on
# https://www.17lands.com/public_datasets before the first download and fix
# SEVENTEEN_LANDS_CUBE below if it differs.
SEVENTEEN_LANDS_BASE = "https://17lands-public.s3.amazonaws.com/analysis_data"


@dataclass(frozen=True)
class SeventeenLandsDataset:
    expansion: str
    event_type: str

    def url(self, kind: str) -> str:
        if kind not in ("draft", "game", "replay"):
            raise ValueError(f"unknown 17Lands data kind: {kind}")
        return (
            f"{SEVENTEEN_LANDS_BASE}/{kind}_data/"
            f"{kind}_data_public.{self.expansion}.{self.event_type}.csv.gz"
        )

    def filename(self, kind: str) -> str:
        return self.url(kind).rsplit("/", 1)[-1]


SEVENTEEN_LANDS_CUBE = SeventeenLandsDataset(expansion="Cube", event_type="PremierDraft")

# Target cubes for now (see project memory): LSV's cube and the Arena cube.
CUBE_COBRA_TARGETS = {"lsv": "LSVCube"}
CUBE_COBRA_JSON_URL = "https://cubecobra.com/cube/api/cubeJSON/{cube_id}"

SCRYFALL_BULK_INDEX = "https://api.scryfall.com/bulk-data"
USER_AGENT = "cube-draft-bot/0.1"
