"""Paths and dataset locations shared by every phase."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("CUBEBOT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = Path(os.environ.get("CUBEBOT_DATA", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"

# 17Lands publishes gzipped CSVs under this prefix (verified 2026-11-30 against
# https://www.17lands.com/public_datasets; the old 17lands-public S3 bucket now
# returns 403). The Arena Powered Cube is listed as expansion "Cube_-_Powered"
# with PremierDraft and TradDraft event types.
SEVENTEEN_LANDS_BASE = "https://data.17landscapes.com/analysis_data"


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


SEVENTEEN_LANDS_CUBE = SeventeenLandsDataset(expansion="Cube_-_Powered", event_type="PremierDraft")
SEVENTEEN_LANDS_CUBE_TRAD = SeventeenLandsDataset(expansion="Cube_-_Powered", event_type="TradDraft")

# Target cubes for now (see project memory): LSV's cube and the Arena cube.
CUBE_COBRA_TARGETS = {"lsv": "LSVCube", "friend": "9cdba872-493c-4931-adca-6f026e4338a3", "synergy": "synergy", "vintage": "modovintage"}
# Cube Cobra ids (cubes.json "id" / pick "cube" field) for the same targets.
CUBE_COBRA_TARGET_IDS = {"lsv": "a525ebe1-c9c0-471c-aca3-772f91bf4145", "friend": "9cdba872-493c-4931-adca-6f026e4338a3",
                         "synergy": "5fab13510efe0d1071b87fae",  # Caleb Gannon's Powered Synergy Cube
                         "vintage": "5d2cb3f44153591614458e5d"}  # MTGO Vintage Cube
CUBE_COBRA_EXPORT_DIR = RAW_DIR / "cubecobra_export"
CUBE_COBRA_MODEL_DIR = RAW_DIR / "cubecobra_model"
# Upload time of the public model files (2026-07-03T22:45Z); export picks after
# this cannot be in its training data.
CUBE_COBRA_MODEL_RELEASE_MS = 1783118700000
CUBE_COBRA_SCAN_DIR = DERIVED_DIR / "cubecobra_scan"
CUBE_COBRA_JSON_URL = "https://cubecobra.com/cube/api/cubeJSON/{cube_id}"

SCRYFALL_BULK_INDEX = "https://api.scryfall.com/bulk-data"
USER_AGENT = "cube-draft-bot/0.1"
