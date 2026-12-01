# index/ — Event index, similarity search and dashboard (Person C: Likhitha P)

| File | Contents |
|---|---|
| `eventindex.py` | builds the SQLite index + embedding matrix, `EventIndex` (filter, similarity, audio), retrieval evaluation, CLI |
| `app.py` | Streamlit dashboard, including live analysis of recorded/uploaded audio |
| `search_eval.csv` | retrieval results on Anjali's (Person A) nights (for the report) |

## Run

```bash
conda activate api
pip install "streamlit>=1.40" plotly pandas            # + the detection requirements (TensorFlow for the live tab)

python detection/detect.py --nights generator/out/nights --out detection/output
python detection/evaluate.py prepare-gt --gt generator/out/ground_truth.csv --esc50 data/ESC-50-master --out data/ground_truth_ours.csv
python index/eventindex.py build --events detection/output/events.csv --nights generator/out/nights --gt data/ground_truth_ours.csv
streamlit run index/app.py                               # http://localhost:8501, Ctrl+C to stop
```
Rebuild the index after rerunning detection (seconds). `--gt` is optional (no ground-truth overlay / evaluation without it).
New recordings: put the WAVs in a folder, run `detect.py` and `eventindex.py build` on that folder (with another `--db`),
then `streamlit run index/app.py -- --db that.db`.

## Database (`index/events.db`) and embeddings (`index/embeddings.npy`)

```sql
events(event_id PK, night_id, start_s, end_s, duration_s, class, confidence, level_db, snr_db, top_label, emb_row)
nights(night_id PK, audio_path, duration_s, n_events)
ground_truth(night_id, start_s, end_s, class, src_class, snr_db)        -- class: one of the 6 or "other"
```
Indexes on `events(night_id, start_s)`, `events(class)`, `ground_truth(night_id, start_s)`. Each event's 1024-d
mean YAMNet embedding is L2-normalised into row `emb_row` of `embeddings.npy`; cosine similarity is one
matrix-vector product (well under 1 ms for thousands of events, so no FAISS needed: `IndexFlatIP` would give
identical results).

```bash
python index/eventindex.py search --class dog_bark --night night_03
python index/eventindex.py search --similar 42 --k 5 --same-class
sqlite3 index/events.db "SELECT class, COUNT(*), AVG(confidence) FROM events GROUP BY class"
```

## Dashboard tabs

- **Timeline**: filters (night, classes, min. confidence, loudness, time window); one row per class with detected
  events in colour, ground truth in grey underneath, non-target sounds in an extra row; counts; clickable table; CSV download.
- **Event & similar sounds**: play an event, see what the ground truth says was there; top-k most similar sounds over
  all nights (same class only / other nights only), each playable.
- **Record / upload**: record with the microphone in the browser or upload a WAV/FLAC/OGG/MP3. YAMNet and the full
  detector run on it at once: YAMNet's top labels, detected events (timeline + table), and the most similar sounds in
  the index for any detected event or the whole recording. *Lenient detection* (default thresholds, no rejection)
  helps for short laptop/phone recordings. Needs TensorFlow (the detection environment); YAMNet loads once (~5 s).
- **Overview**: events per 10 minutes, events and ground truth per class × night.

Colours follow a fixed, colour-vision-deficiency-validated order; every class also has its own labelled row.

## Retrieval evaluation

```bash
python index/eventindex.py eval --k 1 5 10 --csv index/search_eval.csv
```
Each detected event overlapping a ground-truth event gets its true label (our 6 classes + other, and Anjali's 23
classes); precision@k = share of its k nearest neighbours with the same label, against random. On Anjali's nights:
precision@1 0.72 (random 0.31) for our classes and 0.63 (random 0.05) for Anjali's 23 classes; non-target sounds
retrieve their own kind (vacuum cleaner 0.64, sneeze 0.67 @5), so the embeddings separate sounds the
classifier confuses. Weak for noise-like sounds (engine, door creak, rain).

## Troubleshooting

| Problem | Fix |
|---|---|
| `index/events.db not found` | run `eventindex.py build` |
| "audio not available" | the night WAVs moved: rebuild with the right `--nights` |
| dashboard shows old data | rebuild the index, then restart streamlit (the index is cached) |
| no record button | `pip install -U "streamlit>=1.40"` (uploading still works) |
| browser asks for microphone | allow it (Safari: only on `localhost`, which is the default) |
