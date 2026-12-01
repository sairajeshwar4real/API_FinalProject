# detection/ — Sound event detection with YAMNet (Person B: Sai Rajeshwar Valiveti)

Night recordings (WAV) → pretrained YAMNet → events in 6 classes (`traffic, voices, alarm, dog_bark, snoring,
door`) with time, confidence, loudness and an embedding per event, for the index/dashboard and the evaluation.

| File | Contents |
|---|---|
| `detect.py` | everything to run detection: class definitions, YAMNet over long files, frames → events, CLI |
| `evaluate.py` | test/dev nights, adapting Anjali's (Person A) ground truth, scoring, threshold sweep, error analysis, self-test |
| `thresholds.json` | final per-class thresholds (tuned on dev nights with non-target sounds, rejection on) |
| `thresholds_plain.json` | thresholds tuned the same way but without rejection (ablation: `--no-reject`) |
| `yamnet_class_map.csv` | YAMNet's 521 class names (only used by the self-test) |
| `sample_output/` | example output in the exact format (fake values) |

## Setup and run

```bash
conda activate api                                   # Python 3.11
pip install numpy scipy soundfile tensorflow tensorflow-hub "setuptools<81"
python detection/evaluate.py selftest                 # no TensorFlow needed -> "ALL TESTS PASSED"

python detection/detect.py --nights generator/out/nights --out detection/output
```
The first run downloads YAMNet (TF-Hub) and takes ~1–2 min per hour of audio on a MacBook; the YAMNet
output is cached in `detection/output/frames/`, so later runs (other options, thresholds) take seconds.
Use `--recompute` if the audio changed.

## Output: `detection/output/events.csv`

| column | meaning |
|---|---|
| `night_id` | file name without extension |
| `start_s`, `end_s` | seconds from the start of the night |
| `class` | one of the 6 classes |
| `confidence` | peak YAMNet score of the class during the event (0–1) |
| `level_db` | mean loudness of the event (dBFS) |
| `embedding_file` | 1024-d float32 `.npy` (mean YAMNet embedding), relative to the CSV's folder |
| `event_id`, `snr_db`, `top_label`, `frame_start`, `frame_end` | id, loudness above the night's background, YAMNet label that fired, frame indices |

The first 7 columns are the team contract.

## How it works (`detect.py`)

1. **YAMNet** (16 kHz mono; one 0.975 s window every 0.48 s) gives 521 AudioSet scores and a 1024-d embedding
   per frame, plus a 20 ms loudness track. Long nights run in chunks aligned to the 0.48 s grid, so the
   result equals a single call on the whole file.
2. **Class score** per frame = max over the AudioSet labels mapped to the class (`YAMNET_TO_OURS`).
3. **Rejection**: a frame keeps a class only if no *specific* non-target label (Cough, Vacuum cleaner, Cat…)
   scores higher. Ambience and parent labels (`NEUTRAL_LABELS`) never veto.
4. **One class per frame**: the strongest (score ÷ class threshold).
5. **Hysteresis**: frames ≥ 0.75 × threshold are active; a run becomes an event only if it peaks above the
   threshold. Same-class runs closer than 1 s merge (snoring 3 s, voices 2 s, dog_bark 2 s: bursty sounds).
6. **Boundaries** from frame centres, then snapped to where the 100 ms-smoothed loudness is 6 dB above the
   night's median level (searched ±0.5 s).
7. **Cross-class suppression**: an event ≥ 50 % covered by a stronger event of another class is dropped.
8. Per event: peak score, mean loudness, loudness above background, mean embedding.

All steps are on by default; ablations: `--no-reject`, `--no-exclusive`, `--no-nms`, `--no-refine`,
`--class-gap` (no values = no per-class gaps), `--thresholds other.json`.

## Evaluation (`evaluate.py`)

```bash
# Anjali's (Person A) ground truth -> our classes (+ "other" = non-target sounds), start/end tightened to the audible part
python detection/evaluate.py prepare-gt --gt generator/out/ground_truth.csv --esc50 data/ESC-50-master --out data/ground_truth_ours.csv

# score (test set = Anjali's nights; clean nights 1-4 and overlapping nights 5-6 separately)
python detection/evaluate.py score --gt data/ground_truth_ours.csv --events detection/output/events.csv --nights night_01 night_02 night_03 night_04
python detection/evaluate.py score --gt data/ground_truth_ours.csv --events detection/output/events.csv --nights night_05 night_06

# explain errors: confusion / non-target sound / ghost / fragment, misses, recall per 5 dB SNR bin
python detection/evaluate.py diagnose --gt data/ground_truth_ours.csv --events detection/output/events.csv --summary

# development nights (target + non-target ESC-50 sounds A does not use) and threshold tuning on them
for i in 1 2 3; do python detection/evaluate.py make-night --esc50 data/ESC-50-master --out data/dev_nights --night-id dev_0$i --distractor-frac 0.5 --seed $i; done
python detection/evaluate.py merge-gt data/dev_nights
python detection/detect.py --nights data/dev_nights --out detection/output_dev
python detection/evaluate.py sweep --gt data/dev_nights/ground_truth.csv --frames detection/output_dev/frames --write-thresholds detection/thresholds.json
```

Matching: same night and class, one-to-one, highest confidence first. Default `--criterion overlap` (any
overlap = found; timing error reported separately); `--criterion onset --collar 1` is the strict variant.
Thresholds are tuned **only** on the dev nights; Anjali's nights are the untouched test set.

## Data splits

| Role | Data |
|---|---|
| training | none (YAMNet is pretrained) |
| tuning | 3 dev nights × 1 h, ~150 events each, 50 % non-target sounds, −50 dBFS pink background |
| test | Anjali's (Person A) 6 nights × 1 h (223 events, 103 in our classes; nights 5–6 have overlapping events) |

Caveat: dev and test nights both draw from ESC-50 (different non-target categories, partly the same target clips).

## Results so far (Anjali's nights, overlap criterion)

| Setup | nights 1–4 P / R / F1 | nights 5–6 P / R / F1 |
|---|---|---|
| tuned on target-only dev nights, no rejection | 0.33 / 0.83 / 0.47 | 0.37 / 0.65 / 0.48 |
| tuned on dev nights with non-target sounds, no rejection | 0.35 / 0.63 / 0.45 | 0.37 / 0.51 / 0.43 |
| **final**: same, with rejection | 0.37 / 0.67 / 0.48 | 0.36 / 0.47 / 0.40 |

Recall rises with loudness (≈0.57 below 10 dB SNR, ≈0.9 above 15 dB). Most false positives are non-target
sounds (vacuum cleaner → alarm/traffic, cough/sneeze/cat → voices). Rejection helped precision on the dev
nights; on the small test set (≈60 target events per split) the differences are within noise.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` (the deprecation warning is harmless) |
| YAMNet download fails | download from kaggle.com/models/google/yamnet, pass `--model path/to/folder` |
| results unchanged after new audio | `--recompute` |
| zsh `quote>` when pasting commands | paste without `#` comment lines, or `setopt interactivecomments` |
