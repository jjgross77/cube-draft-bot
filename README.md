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

### Cube Cobra export and draft-model baseline

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA build
python -m cubebot fetch-cubecobra   # metadata + decks (~4 GB) + model (~300 MB), then streams picks
python -m cubebot count-cubecobra   # export totals + LSVCube drafts/picks -> counts_cubecobra.json
python -m cubebot baseline          # model pick agreement -> baseline_*.json
```

The export lives in the public bucket `s3://cubecobra-public/export/` (refreshed
roughly every three months; see `cubebot/data/cubecobra_export.py` for the
layout). Its `picks/` folder is about 136 GB, so `fetch-cubecobra` never stores it:
it streams each batch once, writes a per-batch summary to
`data/derived/cubecobra_scan/pick_batches.jsonl`, and keeps only target-cube picks
(`picks_lsv.jsonl`). The scan resumes where it stopped; `--limit N` scans N batches.

The model is Cube Cobra's production draft bot, published as TF.js weights in
`s3://cubecobra-public/model/`. `cubebot/cubecobra_model.py` loads it into PyTorch.
The model has its own `indexToOracleMap.json`, which differs from the export's,
so cards are always translated through oracle ids.

## Phase 2: labeling tool

```bash
python -m cubebot build-decks          # 17Lands decks with >= 6 games -> data/derived/decks_17lands.jsonl
python -m cubebot make-batch --n 60    # labeling/batches/batch_NNN.json (+ .truth.json, never shown)
python -m cubebot score-labels labels_batch_001_*.json   # accuracy on clear pairs, consistency on repeats
```

To label, open `labeling/index.html` in a browser and use **Open batch…** to pick
a batch file. You can also serve the folder (`python -m http.server -d labeling 8765`)
and open `http://localhost:8765/?batch=batches/batch_001.json`. Keys: `1` A is
better, `2` B is better, `3` too close, `u` undo. Labels are kept in the browser
(localStorage) until you export them with **Export labels**.

Batches mix pairs with a clear win-rate gap (>= 15 points) and near-equal pairs
(<= 3 points). From the second batch on, about 10% are repeats of earlier pairs
(sides may be swapped) to measure consistency.

## Draft simulator and viewer

Watch 8 bots draft a cube: every pack, every pick with the bot's per-card scores,
each seat's pool as it grows, and the final 40-card decks.

```bash
python -m cubebot sim-cube                       # data/derived/sim_cubes/{lsv,arena}.json
python -m cubebot draft-viewer                   # opens http://127.0.0.1:8766, pick cube + bots, Start draft
python -m cubebot simulate --cube lsv --bots cubecobra --seed 7   # or make a log from the command line
```

### Draft at a table of bots

Open `http://127.0.0.1:8766/table` (or **Draft at a table…** in the viewer), pick a cube and the bots, and sit
down. Add friends to seat them around the same table (2 players sit at seats 1 and 5); each gets an invite link
to join from their own browser. Start the server with `--host 0.0.0.0` so friends on your network can reach it.
Bots pick as soon as a pack arrives; packs pass once every player has picked. At the end you see your deck
(built by the same deckbuilder as the bots, with its predicted win rate), every seat's deck, and where your picks
differed from `ours_running`'s. The full log opens in the viewer, where human seats show the bot's scores.

Decks are built with the real deckbuilder (`evaluators/builder.py`) and scored with the outcome model when the
17Lands game file and model cache are on disk; without them the simple builder runs.

`sim-cube` needs `fetch-cubes` (LSVCube) and, for the Arena cube, the 17Lands draft
file plus Cube Cobra's `carddict.json`. Logs are saved in `data/derived/drafts/`; the
viewer (`viewer/index.html`) can also open a log file directly or by drag and drop.
Viewer keys: `←`/`→` step, space play/pause, `1`-`8` or `↑`/`↓` pick a seat,
`End` final decks, `i` images on/off.

### Custom cards and custom cubes

Cards that aren't on Scryfall go in a JSON or CSV file (see `examples/custom_cards.json`
and `cubebot/sim/custom.py` for the fields: name, mana_cost, type_line, oracle_text,
power/toughness, optional image). Build a cube from a list, from an existing cube, or both:

```bash
python -m cubebot sim-cube --key mycube --name "My Cube" --list mycube.txt --custom mycards.json
python -m cubebot sim-cube --key lsv_plus --base lsv --custom mycards.json --remove cut.txt
python -m cubebot sim-cube --key friend --cubecobra 9cdba872-493c-4931-adca-6f026e4338a3 [--custom more.json]
python -m cubebot simulate --cube mycube --bots ours
```

Cube Cobra custom cards (`cardID` "custom-card") come in with their name, type line,
mana value, colours and image; Cube Cobra has no rules-text field, so the card's notes
are used as its text (a custom card file with the same name can fill in the rest).
Custom cards replace same-named cards and are added otherwise. The `ours` bot gives
cards it never saw in training (custom or new) a content-only vector, built from
their text with the same pipeline as the training cards (MiniLM on CPU). The viewer
draws custom cards without an image as a text frame.

Bots (`cubebot/sim/bots.py`): `cubecobra` (Cube Cobra's draft model, needs torch and
the model files), `heuristic` (card ELO plus colour commitment, no model), `random`.
Line-ups join bots with `+` and cycle them over the 8 seats (`cubecobra+heuristic`).
A new bot is a class with `name` and `pick(view) -> Pick`, registered in `BOTS`; the
view carries the pack, pool, every earlier pack the seat saw, pack size and a seeded
rng, and `Pick.info` can hold structured data (e.g. lane beliefs) that the viewer
shows beside the pick. Decks come from `deckbuild.build_deck` (best colour pair by
ELO, 23 spells + 17 lands) unless the bot defines `build_deck`.

Truth comes from each finished Premier Draft run's final record (a run ends at 7
wins or 3 losses; `build-decks` writes these to `data/derived/runs_17lands.jsonl`).
About 75% of each batch are clear pairs, a 6-7 win run against a 0-1 win run. The
other 25% are near pairs, two runs with the identical final record. From the second
batch on, about 10% are repeats of earlier pairs (sides may be swapped) to measure
consistency. The original win-rate method (6+ game decks, >= 15 point gap) is still
available with `make-batch --truth win-rate`. `--name batch_001` regenerates an
existing batch in place.

## Phase 3: archetype lanes

```bash
pip install -e '.[lanes]'
python -m cubebot lsv-decks        # LSVCube built decks from the Cube Cobra export -> decks_lsvcube.jsonl
python -m cubebot card-features    # Scryfall oracle data + Tagger tags + MiniLM text embeddings -> card_features.parquet
python -m cubebot lanes            # lanes.json, lane_membership.npz, labeling/lanes_report.html
```

Lanes are fit on what cards do, not their colors or names. Each card's rules text
is embedded with the card name and colored mana symbols removed, and the embeddings
are clustered into 60 card functions. A deck is then a count of functions,
Tagger tags, types and mana values over its nonland cards. NMF (k = 15) on those
counts gives each deck a soft mix of lanes. The fit uses all 6,168 LSVCube decks
and a sample of 8,000 17Lands runs, so neither cube dominates.

## Phase 4: our draft model

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m cubebot model-data                       # 3.2M picks with seat history -> data/derived/draftmodel/
python -m cubebot train-model --epochs 8           # model + ablations (no history, no card offsets) vs Cube Cobra
python -m cubebot train-model --epochs 12 --dim 192 --no-ablations   # the final model
python -m cubebot model-report                     # docs/draft_model_comparison.md-style table
python -m cubebot simulate --cube lsv --bots ours  # 8 copies of our bot
```

Training checkpoints every epoch; add `--resume` to continue after an interruption.
Promote a trained model to the bot by copying `model_dN_eM.pt` to `model_full.pt`.
Results: `docs/draft_model_comparison.md`.

## Lane roles, deck requirements and mana

```bash
python -m cubebot lane-roles   # -> data/derived/lane_roles.json, lanes report section, docs/guide_findings.md
```

Enabler/payoff/glue roles for the synergy lanes are hand-tagged in
`cubebot/resources/roles_source.py` (one-line rationale per card) and written to
`cubebot/resources/card_roles.json`. Interaction, finisher and mana-source
flags (`cubebot/deckfeatures.py`) are rule-based on Scryfall data and Tagger tags,
so the deckbuilder can reuse them as requirement checks.

## Phase 5: deck evaluators

```bash
python -m cubebot train-outcome                 # deck -> game win rate model (+ held-out evaluation)
python -m cubebot evaluate-pods --pods 100      # 8-seat pods per cube, ours vs Cube Cobra, scored
python -m cubebot cube-report --cube friend     # profile another Cube Cobra cube (overlap, unseen cards, lanes)
python -m cubebot extract-cube --cube synergy   # pull one cube's picks from the export (resumable)
```

- `cubebot/evaluators/builder.py`: deckbuilder (card power + our model's in-context score;
  2 colors preferred, splash only with 4+ sources, Karsten source targets, enabler/payoff
  share in synergy lanes, 4+ finishers in control). `run_draft(builder=...)` uses it for every seat.
- `cubebot/evaluators/goldfish.py`: Monte Carlo of turns 1-4 (color screw, on-curve plays,
  mana spent); pass/fail thresholds = 10th percentile of 6-7 win 17Lands decks.
- `cubebot/evaluators/outcome.py`: gradient-boosted deck -> win rate model; skill is an input,
  decks are scored as if piloted by a 0.66 drafter.

### Unseen and custom cards

`python -m cubebot unseen-cards` hides 10% of cards from training entirely and measures how
the model scores them. Training with offset dropout (`train-model --offset-dropout 0.15`)
makes the content-only path calibrated: the production model is trained this way, so cards
it never saw (custom cards, new printings) get sensible scores from their rules text.

### Batch 2: within-archetype pairs with attribute ratings

```bash
python -m cubebot make-batch --n 30 --within --near-share 0.2   # same main lane (or lane class)
```

Both decks of a pair share an archetype, shown at the top of the page. Rate each deck 1-5 on
mana base, curve/speed, interaction, plan to win, cohesion and (optionally) overall; the A/B
choice is optional. Keys: 1-5 rate the highlighted row and move on, arrows move, z/x/c pick
A/B/too close, Enter saves. `score-labels` then also reports how each rated attribute tracks
the matching measured features (castability/goldfish, curve, interaction, finishers, lane
focus and balance, outcome model) and actual wins.

## Deck review

Paste a deck (Arena's **Export** text, or "1 Card Name" lines) or drop an Arena deck-builder screenshot, and get
a predicted game win rate, a letter grade against 17Lands Arena Powered Cube decks, 0-10 ratings for card quality,
curve, mana and fixing, interaction, threats and finishers, color count and focus/synergy, and sideboard swaps
ranked by how much they raise the predicted win rate (with an "apply" button that re-reviews).

```bash
python -m cubebot review-bundle      # on the desktop: data/derived/review_bundle/ (model trees, cards, reference stats)
python -m cubebot deck-review        # http://127.0.0.1:8767
python -m cubebot review-site --out dist/review   # static copy for any static host (runs in the browser via Pyodide)
```

The scorer is the outcome model (`cubebot/evaluators/outcome.py`). `review-bundle` exports its trees to plain
JSON (`cubebot/review/trees.py`, checked against scikit-learn's predictions on export), so the reviewer needs
only numpy and runs unchanged in the browser. Ratings compare the deck with quantiles of the same features over
17Lands decks and with 6-7 win decks. Screenshot reading uses Claude vision (`cubebot/review/vision.py`) and
needs `pip install anthropic` plus `ANTHROPIC_API_KEY` on the server (`REVIEW_VISION_MODEL`, default
`claude-opus-5-5`); on a static site it needs a proxy URL (`review-site --vision-url`). Pasting the Export text
needs neither.
