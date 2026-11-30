# cube-draft-bot

Draft bots for Magic cubes that read signals, plan around archetype lanes, and
build working decks. Current targets are **LSVCube** (Cube Cobra) and the
**Arena Powered Cube** (17Lands data).

The design, the seven phases, and how success is measured are in the project
plan doc ("Cube Draft Bot: Project Plan").

## Phase 1: data and baseline

Run this on the desktop. Data lands in `data/` (gitignored), and you can
override the location with `CUBEBOT_DATA=/path`.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
python -m cubebot download      # 17Lands Powered Cube draft + game files
python -m cubebot count         # drafts, picks, games, skill buckets -> data/derived/
python -m cubebot fetch-cubes   # Cube Cobra lists for the target cubes
python -m cubebot overlap       # LSVCube's overlap with the Arena card pool
pytest
```

The data is the 17Lands Powered Cube PremierDraft files from
`data.17landscapes.com` (about 120 MB in total).

Still to come in phase 1: the Cube Cobra public export and streaming
preprocessor, and loading the CubeCobraML model to record baseline numbers
(including contested-pick accuracy) for both cubes.
