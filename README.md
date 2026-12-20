# NightIndex: night-time sound event detection and indexing

Course project for *Audio Processing and Indexing* (Universiteit Leiden, December 2026).

We detect, index and search sound events (traffic, voices, alarm, dog bark, snoring, door) in synthetic
night-time recordings. A pretrained YAMNet model finds the events, a SQLite index with embedding search
makes them searchable, and a Streamlit dashboard lets you explore a night, play events, find similar
sounds and analyse a new recording live.

```
night generator -> detection (YAMNet) -> event table + embeddings -> index + dashboard -> evaluation
 generator/          detection/               events.csv             index/              detection/evaluate.py
```

## Team

| Member | Student no. | Part |
|---|---|---|
| Anjali Yadav | 4886828 | `generator/`: synthetic nights and ground truth |
| Sai Rajeshwar Valiveti | 4995902 | `detection/`: YAMNet detection, evaluation and threshold tuning |
| Likhitha Priyanka K | 5004179 | `index/`: SQLite index, similarity search, Streamlit dashboard |
| Sohan | 4764552 | [add role: e.g. evaluation, figures, report] |

## Repository layout

| Path | Contents |
|---|---|
| `generator/make_nights.py` | builds one-hour synthetic nights from ESC-50 clips (+ ground-truth CSV and plots) |
| `detection/detect.py` | YAMNet over long files, frames to events, writes `events.csv` and embeddings |
| `detection/evaluate.py` | ground-truth adaptation, scoring, threshold sweep, error analysis, dev-night generator, self-test |
| `detection/thresholds.json` | final per-class thresholds (tuned on dev nights, rejection on) |
| `detection/thresholds_plain.json` | thresholds tuned without rejection (ablation) |
| `index/eventindex.py` | builds the SQLite index, similarity search, retrieval evaluation (CLI) |
| `index/app.py` | Streamlit dashboard |
| `index/search_eval.csv` | retrieval results (precision@k) |
| `data/ground_truth_ours.csv` | ground truth mapped to our 6 classes (used for the demo) |
| `eval/` | reserved for evaluation figures |

Each folder has its own README with details (`detection/README.md`, `index/README.md`).

Event table contract (`events.csv`): `night_id, start_s, end_s, class, confidence, level_db, embedding_file`.
Classes: `traffic, voices, alarm, dog_bark, snoring, door`.

## Data

The audio is too large for GitHub. The night WAVs and other large files are on Google Drive:
https://drive.google.com/drive/folders/14PhhvsbJ8ptSEm2NHB5O2fQtU06vai08?usp=share_link

Or generate them yourself (steps 3 and 4 below). Source clips come from ESC-50 (Piczak, 2015).

## Setup

Use Python 3.10 to 3.12 (TensorFlow does not support newer versions yet).

```bash
git clone https://github.com/sairajeshwar4real/API_FinalProject.git
cd API_FinalProject
python3.12 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the full pipeline

Run everything from the repository root.

```bash
# 1. Download ESC-50 (~650 MB) into data/ESC-50-master
python generator/make_nights.py --download

# 2. Generate 6 one-hour nights and ground truth into generator/out/
python generator/make_nights.py --esc50 data/ESC-50-master --out generator/out

# 3. Detect events with YAMNet (first run downloads the model; ~1-2 min per hour of audio)
python detection/detect.py --nights generator/out/nights --out detection/output

# 4. Map the ground truth to our 6 classes
python detection/evaluate.py prepare-gt --gt generator/out/ground_truth.csv \
    --esc50 data/ESC-50-master --out data/ground_truth_ours.csv

# 5. Build the index (creates index/events.db and index/embeddings.npy)
python index/eventindex.py build --events detection/output/events.csv \
    --nights generator/out/nights --gt data/ground_truth_ours.csv

# 6. Start the dashboard at http://localhost:8501
streamlit run index/app.py
```

If you use the WAV files from Google Drive, put them in `generator/out/nights/` and skip steps 1 and 2.
Steps 1 to 5 only need to be done once; `events.db`, the nights and `data/` are local and not in git.

Evaluate the detector and the search:

```bash
python detection/evaluate.py score --gt data/ground_truth_ours.csv --events detection/output/events.csv \
    --nights night_01 night_02 night_03 night_04            # clean nights
python detection/evaluate.py score --gt data/ground_truth_ours.csv --events detection/output/events.csv \
    --nights night_05 night_06                              # nights with overlaps
python detection/evaluate.py diagnose --gt data/ground_truth_ours.csv --events detection/output/events.csv --summary
python index/eventindex.py eval --k 1 5 10 --csv index/search_eval.csv
```

Tuning on development nights (with non-target sounds) is described in `detection/README.md`.
Self-test without TensorFlow: `python detection/evaluate.py selftest`.

## Dashboard

- **Timeline:** filters for night, class, confidence, loudness and time window; detected events in colour, ground truth in grey.
- **Event & similar sounds:** play an event and list its most similar sounds across all nights.
- **Record / upload:** record with the microphone or upload a clip; the detector and the similarity search run on it live.
- **Overview:** events per 10 minutes and per class and night.

## Results (6 synthetic test nights, 223 events, 103 in our classes; overlap matching)

| Setup | Nights 1-4 (P / R / F1) | Nights 5-6 (P / R / F1) |
|---|---|---|
| Tuned on dev nights, no rejection (baseline) | 0.35 / 0.63 / 0.45 | 0.37 / 0.51 / 0.43 |
| **Final** (with rejection of non-target sounds) | 0.37 / 0.67 / 0.48 | 0.36 / 0.47 / 0.40 |

- Recall rises with loudness: about 0.57 below 10 dB above the background, about 0.9 above 15 dB.
- Most false positives are non-target sounds (vacuum cleaner, cough, cat) that resemble a target class.
- Similar-sound search: precision@1 0.72 (random 0.31) for our classes; 0.63 (random 0.05) for the 23 generator classes.

Limitations: the nights are synthetic and cleaner than real bedrooms; the test set is small (about 60 target
events per split); dev and test nights partly share target clips. Results are indicative, not final.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'soundfile'` (or another module) | activate the venv and run `pip install -r requirements.txt` |
| `No module named 'pkg_resources'` | `pip install "setuptools<81"` (already in `requirements.txt`) |
| `SSL: CERTIFICATE_VERIFY_FAILED` on download (macOS) | run `Install Certificates.command` in your Python folder, or download with `curl -L -o data/ESC-50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip` and rerun `--download` |
| TensorFlow will not install | check `python --version` is 3.10 to 3.12 |
| `index/events.db not found` | run step 5 (`eventindex.py build`) |
| "audio not available" in the dashboard | the night WAVs moved; rebuild the index with the right `--nights` |
| dashboard shows old data | rebuild the index, then restart Streamlit |
| results unchanged after new audio | add `--recompute` to `detect.py` |
| no record button | `pip install -U "streamlit>=1.40"` (uploading still works) |

## References

1. Gemmeke et al. (2017). Audio Set: An ontology and human-labeled dataset for audio events. ICASSP.
2. Hershey et al. (2017). CNN architectures for large-scale audio classification. ICASSP. (YAMNet: https://tfhub.dev/google/yamnet/1)
3. Piczak (2015). ESC: Dataset for environmental sound classification. ACM Multimedia.
4. Salamon, Jacoby and Bello (2014). A dataset and taxonomy for urban sound research. ACM Multimedia.
