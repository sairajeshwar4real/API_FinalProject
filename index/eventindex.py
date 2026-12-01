"""Event index (Person C): SQLite database + YAMNet-embedding similarity search + retrieval evaluation.

  python index/eventindex.py build --events detection/output/events.csv --nights generator/out/nights \
        --gt data/ground_truth_ours.csv                       # -> index/events.db + index/embeddings.npy
  python index/eventindex.py search --class dog_bark --night night_03
  python index/eventindex.py search --similar 42 --k 5 [--same-class]
  python index/eventindex.py eval --k 1 5 10 --csv index/search_eval.csv

Database: events(event_id, night_id, start_s, end_s, duration_s, class, confidence, level_db, snr_db, top_label,
emb_row), nights(night_id, audio_path, duration_s, n_events), ground_truth(night_id, start_s, end_s, class,
src_class, snr_db). embeddings.npy holds the L2-normalised 1024-d YAMNet embeddings (row = emb_row), so cosine
similarity is one matrix-vector product. eval: every detected event that overlaps a ground-truth event gets
its true label; precision@k = share of its k nearest neighbours with the same label (vs. random).
"""
import argparse, csv, glob, os, sqlite3, sys

import numpy as np
import pandas as pd
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "detection"))

SCHEMA = """
DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS nights; DROP TABLE IF EXISTS ground_truth;
CREATE TABLE events (event_id INTEGER PRIMARY KEY, night_id TEXT NOT NULL, start_s REAL NOT NULL, end_s REAL NOT NULL,
    duration_s REAL NOT NULL, class TEXT NOT NULL, confidence REAL, level_db REAL, snr_db REAL, top_label TEXT, emb_row INTEGER);
CREATE INDEX idx_events_night_time ON events(night_id, start_s);
CREATE INDEX idx_events_class ON events(class);
CREATE TABLE nights (night_id TEXT PRIMARY KEY, audio_path TEXT, duration_s REAL, n_events INTEGER);
CREATE TABLE ground_truth (night_id TEXT, start_s REAL, end_s REAL, class TEXT, src_class TEXT, snr_db REAL);
CREATE INDEX idx_gt_night ON ground_truth(night_id, start_s);
"""


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build(events_csv, nights_dir, gt_csv=None, db="index/events.db"):
    rows = list(csv.DictReader(open(events_csv, newline="")))
    if not rows:
        sys.exit("events file is empty")
    base, embs, recs, missing = os.path.dirname(os.path.abspath(events_csv)), [], [], 0
    for i, r in enumerate(rows):
        emb_row, p = None, os.path.join(base, r.get("embedding_file") or "")
        if r.get("embedding_file") and os.path.exists(p):
            v = np.load(p).astype(np.float32).ravel()
            emb_row = len(embs)
            embs.append(v / (np.linalg.norm(v) + 1e-12))
        elif r.get("embedding_file"):
            missing += 1
        s, e = float(r["start_s"]), float(r["end_s"])
        recs.append((int(r["event_id"]) if r.get("event_id") else i + 1, r["night_id"], s, e, e - s, r["class"],
                     fnum(r.get("confidence")), fnum(r.get("level_db")), fnum(r.get("snr_db")), r.get("top_label") or None, emb_row))
    os.makedirs(os.path.dirname(os.path.abspath(db)), exist_ok=True)
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?)", recs)
    audio = {os.path.splitext(os.path.basename(p))[0]: os.path.abspath(p) for p in glob.glob(os.path.join(nights_dir or "", "*.wav"))}
    nights = sorted({r[1] for r in recs})
    con.executemany("INSERT INTO nights VALUES (?,?,?,?)",
                    [(n, audio.get(n), sf.info(audio[n]).duration if n in audio else None, sum(r[1] == n for r in recs)) for n in nights])
    n_gt = 0
    if gt_csv and os.path.exists(gt_csv):
        from detect import to_our_class
        gt = [(g["night_id"], float(g["start_s"]), float(g["end_s"]), to_our_class(g.get("our_class") or g["class"]),
               g["class"], fnum(g.get("snr_db"))) for g in csv.DictReader(open(gt_csv, newline=""))]
        con.executemany("INSERT INTO ground_truth VALUES (?,?,?,?,?,?)", gt)
        n_gt = len(gt)
    con.commit()
    con.close()
    E = np.stack(embs) if embs else np.zeros((0, 1024), np.float32)
    np.save(os.path.join(os.path.dirname(os.path.abspath(db)), "embeddings.npy"), E)
    print(f"indexed {len(recs)} events from {len(nights)} nights -> {db}; embeddings {E.shape}"
          + (f" ({missing} missing)" if missing else "") + (f"; ground truth {n_gt} rows" if n_gt else ""))
    if [n for n in nights if n not in audio]:
        print(f"warning: no audio for {[n for n in nights if n not in audio]} (playback disabled)")


class EventIndex:
    def __init__(self, db="index/events.db"):
        if not os.path.exists(db):
            raise FileNotFoundError(f"{db} not found: run `python index/eventindex.py build` first")
        self.con = sqlite3.connect(db, check_same_thread=False)
        emb = os.path.join(os.path.dirname(os.path.abspath(db)), "embeddings.npy")
        self.E = np.load(emb) if os.path.exists(emb) else np.zeros((0, 1024), np.float32)
        self.events = pd.read_sql("SELECT * FROM events ORDER BY night_id, start_s", self.con)
        self.nights = pd.read_sql("SELECT * FROM nights ORDER BY night_id", self.con)
        self.gt = pd.read_sql("SELECT * FROM ground_truth ORDER BY night_id, start_s", self.con)
        self.by_id = self.events.set_index("event_id", drop=False)
        self.row_to_id = {int(r): int(e) for e, r in zip(self.events.event_id, self.events.emb_row) if pd.notna(r)}

    def query(self, nights=None, classes=None, t_min=None, t_max=None, min_conf=None, level_min=None, level_max=None):
        """SQL filter; times in seconds from the start of the night (events overlapping [t_min, t_max])."""
        where, params = [], []
        for col, vals in (("night_id", nights), ("class", classes)):
            if vals:
                where.append(f"{col} IN ({','.join('?' * len(vals))})")
                params += list(vals)
        for col, op, v in (("end_s", ">=", t_min), ("start_s", "<=", t_max), ("confidence", ">=", min_conf),
                           ("level_db", ">=", level_min), ("level_db", "<=", level_max)):
            if v is not None:
                where.append(f"{col} {op} ?")
                params.append(v)
        return pd.read_sql("SELECT * FROM events" + (" WHERE " + " AND ".join(where) if where else "")
                           + " ORDER BY night_id, start_s", self.con, params=params)

    def event(self, event_id):
        if int(event_id) not in self.by_id.index:
            raise KeyError(f"no event {event_id}")
        return self.by_id.loc[int(event_id)]

    def similar_to(self, vec, k=5, exclude=None, cls=None, not_night=None):
        """Top-k indexed events by cosine similarity to an embedding vector."""
        if len(self.E) == 0:
            return self.events.iloc[0:0].assign(similarity=[])
        sims = self.E @ (vec / (np.linalg.norm(vec) + 1e-12))
        out = []
        for row in np.argsort(-sims):
            eid = self.row_to_id.get(int(row))
            if eid is None or eid == exclude:
                continue
            c = self.event(eid)
            if (cls and c["class"] != cls) or (not_night and c.night_id == not_night):
                continue
            out.append({**c.to_dict(), "similarity": float(sims[row])})
            if len(out) >= k:
                break
        return pd.DataFrame(out)

    def similar(self, event_id, k=5, same_class=False, other_nights_only=False):
        e = self.event(event_id)
        if pd.isna(e.emb_row):
            return self.events.iloc[0:0].assign(similarity=[])
        return self.similar_to(self.E[int(e.emb_row)], k, int(event_id), e["class"] if same_class else None,
                               e.night_id if other_nights_only else None)

    def audio(self, event_id, pad_s=0.5, max_s=15.0):
        """The event's sound cut from its night recording, peak-normalised: (samples, sr) or (None, None)."""
        e = self.event(event_id)
        r = self.nights[self.nights.night_id == e.night_id]
        path = r.iloc[0].audio_path if len(r) else None
        if not path or not os.path.exists(path):
            return None, None
        info = sf.info(path)
        s = max(0.0, e.start_s - pad_s)
        y, sr = sf.read(path, start=int(s * info.samplerate),
                        stop=int(min(info.duration, e.end_s + pad_s, s + max_s) * info.samplerate), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        return (0.9 * y / np.abs(y).max() if np.abs(y).max() > 0 else y), sr

    def gt_for(self, nights=None, t_min=None, t_max=None):
        g = self.gt
        if nights:
            g = g[g.night_id.isin(nights)]
        if t_min is not None:
            g = g[g.end_s >= t_min]
        return g if t_max is None else g[g.start_s <= t_max]


def evaluate(idx, ks=(1, 5, 10), out_csv=None):
    ev = idx.events.copy()
    ev["true_class"], ev["true_src"] = None, None
    for night, g in idx.gt.groupby("night_id"):
        for i in ev.index[ev.night_id == night]:
            ov = (np.minimum(ev.at[i, "end_s"], g.end_s) - np.maximum(ev.at[i, "start_s"], g.start_s)).values
            if (ov > 0).any():
                ev.at[i, "true_class"], ev.at[i, "true_src"] = g.iloc[int(np.argmax(ov))][["class", "src_class"]]
    print(f"{len(ev)} detected events, {ev.true_class.notna().sum()} overlap a ground-truth event "
          f"({(ev.true_class == 'other').sum()} of them a non-target sound)\n")
    summary = []
    for col, name in (("true_class", "our 6 classes (+ other)"), ("true_src", "detailed classes (A's labels)")):
        lab = ev[ev[col].notna() & ev.emb_row.notna()].reset_index(drop=True)
        if len(lab) < 2:
            continue
        X, y = idx.E[lab.emb_row.astype(int).values], lab[col].values
        S = X @ X.T
        np.fill_diagonal(S, -np.inf)
        order, counts = np.argsort(-S, axis=1), pd.Series(y).value_counts()
        chance = np.mean([(counts[c] - 1) / (len(y) - 1) for c in y])
        print(f"== label = {name}")
        for k in ks:
            hits = (y[order[:, :k]] == y[:, None]).mean(axis=1)
            print(f"   precision@{k:<3d} {hits.mean():.3f}   (random: {chance:.3f})")
            summary.append(dict(labels=name, k=k, precision=round(hits.mean(), 3), random=round(chance, 3)))
            if k == ks[min(1, len(ks) - 1)]:
                per = pd.DataFrame({"label": y, "p": hits}).groupby("label").p.agg(["mean", "count"])
        print(f"   per class, precision@{ks[min(1, len(ks) - 1)]}:\n   "
              + per.sort_values("mean", ascending=False).round(3).to_string().replace("\n", "\n   ") + "\n")
    if out_csv:
        pd.DataFrame(summary).to_csv(out_csv, index=False)
        print(f"wrote {out_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--events", default="detection/output/events.csv")
    p.add_argument("--nights", default="generator/out/nights")
    p.add_argument("--gt", help="e.g. data/ground_truth_ours.csv (optional)")
    p.add_argument("--db", default="index/events.db")
    p = sub.add_parser("search")
    p.add_argument("--db", default="index/events.db")
    p.add_argument("--night", nargs="*")
    p.add_argument("--class", dest="classes", nargs="*")
    p.add_argument("--min-conf", type=float)
    p.add_argument("--similar", type=int, help="event_id")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--same-class", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--db", default="index/events.db")
    p.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--csv")
    a = ap.parse_args()
    if a.cmd == "build":
        return build(a.events, a.nights, a.gt, a.db)
    idx = EventIndex(a.db)
    if a.cmd == "eval":
        if idx.gt.empty:
            sys.exit("index has no ground truth: build it with --gt")
        return evaluate(idx, a.k, a.csv)
    cols = ["event_id", "night_id", "start_s", "end_s", "class", "confidence", "level_db", "top_label"]
    pd.set_option("display.width", 160)
    if a.similar is not None:
        print("query:", idx.event(a.similar)[cols].to_dict())
        print(idx.similar(a.similar, a.k, a.same_class)[cols + ["similarity"]].to_string(index=False))
    else:
        df = idx.query(nights=a.night, classes=a.classes, min_conf=a.min_conf)
        print(df[cols].to_string(index=False) + f"\n{len(df)} events")


if __name__ == "__main__":
    main()
