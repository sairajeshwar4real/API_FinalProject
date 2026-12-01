"""Test nights, ground truth and scoring for the detector (Person B).

  python detection/evaluate.py make-night --esc50 data/ESC-50-master --out data/dev_nights --night-id dev_01 \
        --minutes 60 --events 150 --distractor-frac 0.5 --floor-db -50 --seed 1
  python detection/evaluate.py prepare-gt --gt generator/out/ground_truth.csv --esc50 data/ESC-50-master \
        --out data/ground_truth_ours.csv
  python detection/evaluate.py score    --gt data/ground_truth_ours.csv --events detection/output/events.csv
  python detection/evaluate.py diagnose --gt data/ground_truth_ours.csv --events detection/output/events.csv
  python detection/evaluate.py sweep    --gt data/dev_nights/ground_truth.csv --frames detection/output_dev/frames \
        --write-thresholds detection/thresholds.json
  python detection/evaluate.py selftest

Matching (score/sweep/diagnose): same night and class, one-to-one, highest confidence first.
--criterion overlap (default): any time overlap counts as found; onset: |onset difference| <= --collar s.
Ground-truth classes are mapped to ours (A's 23 classes -> 6 + "other"); "other" events are
non-target sounds: never expected, so a detection on one is a false positive ("distractor").
"""
import argparse, csv, glob, json, os, shutil, sys, tempfile
from collections import Counter, defaultdict
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect as D  # noqa: E402

SR = D.SR


# ============================================================== ground truth / events I/O
def load_rows(path):
    rows = list(csv.DictReader(open(path, newline="")))
    for r in rows:
        r["src_class"] = r["class"]
        r["class"] = D.to_our_class(r.get("our_class") or r["class"])
        r["start_s"], r["end_s"] = float(r.get("start_s", r.get("start"))), float(r.get("end_s", r.get("end")))
        r["confidence"] = float(r.get("confidence") or 1.0)
    return rows


def match(gt, pred, collar=1.0, nights=None, criterion="overlap"):
    """Per-class TP/FP/FN and the matched (gt, pred) pairs."""
    G, P = defaultdict(list), defaultdict(list)
    for rows, dst in ((gt, G), (pred, P)):
        for r in rows:
            if nights is None or r["night_id"] in nights:
                dst[(r["night_id"], r["class"])].append(r)
    stats, pairs = {c: dict(tp=0, fp=0, fn=0) for c in D.CLASSES}, []
    for key in set(G) | set(P):
        c = key[1]
        if c not in stats:
            continue
        g = G.get(key, [])
        gs, ge, used = np.array([x["start_s"] for x in g]), np.array([x["end_s"] for x in g]), np.zeros(len(g), bool)
        for p in sorted(P.get(key, []), key=lambda e: -e["confidence"]):
            d = np.abs(gs - p["start_s"])
            if criterion == "overlap":
                d = np.where((gs < p["end_s"]) & (p["start_s"] < ge), d, np.inf)
            d[used] = np.inf
            j = int(d.argmin()) if len(g) else -1
            if j >= 0 and np.isfinite(d[j]) and (criterion == "overlap" or d[j] <= collar):
                used[j] = True
                pairs.append((g[j], p))
                stats[c]["tp"] += 1
            else:
                stats[c]["fp"] += 1
        stats[c]["fn"] += int((~used).sum())
    return stats, pairs


def prf(s):
    p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
    r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def report(stats, pairs):
    print(f"{'class':10s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'prec':>6s} {'rec':>6s} {'F1':>6s}")
    tot = Counter()
    for c in D.CLASSES + ["micro"]:
        s = tot if c == "micro" else stats[c]
        tot.update({} if c == "micro" else s)
        print(f"{c:10s} {s['tp']:4d} {s['fp']:4d} {s['fn']:4d} " + " ".join(f"{v:6.3f}" for v in prf(s)))
    if pairs:
        on = np.array([p["start_s"] - g["start_s"] for g, p in pairs])
        off = np.array([p["end_s"] - g["end_s"] for g, p in pairs])
        print(f"onset error: mean |e| {np.abs(on).mean():.3f} s (bias {on.mean():+.3f}); "
              f"offset error: mean |e| {np.abs(off).mean():.3f} s (bias {off.mean():+.3f})")


def cmd_score(a):
    report(*match(load_rows(a.gt), load_rows(a.events), a.collar, set(a.nights) if a.nights else None, a.criterion))


# ============================================================== threshold sweep (on cached YAMNet frames)
def cmd_sweep(a):
    gt, cfg = load_rows(a.gt), D.config_from_args(a)
    loaded = [(os.path.basename(f)[:-4], *D.load_frames(f)) for f in sorted(glob.glob(os.path.join(a.frames, "*.npz")))
              if not a.nights or os.path.basename(f)[:-4] in a.nights]
    if not loaded:
        sys.exit("no cached frames matched; run detect.py first")
    use = {n for n, *_ in loaded}
    for _, fr, _ in loaded:
        fr.pop("embeddings", None)
    table = defaultdict(list)
    for t in np.round(np.arange(0.05, 0.701, 0.025), 3):
        cfg.thresholds = {c: float(t) for c in D.CLASSES}
        pred = [dict(night_id=n, **{k: e[k] for k in ("class", "start_s", "end_s", "confidence")})
                for n, fr, names in loaded for e in D.detect_events(fr, names, cfg)[0]]
        stats, _ = match(gt, pred, a.collar, use, a.criterion)
        for c in D.CLASSES:
            table[c].append((t, *prf(stats[c])))
    n_gt = Counter(g["class"] for g in gt if g["night_id"] in use)
    best = {}
    print(f"tuned on: {sorted(use)}")
    for c in D.CLASSES:
        if not n_gt[c]:
            best[c] = D.DEFAULT_THRESHOLDS[c]
            print(f"{c:10s} no GT events -> keeping default {best[c]:.3f}")
            continue
        top = max(x[3] for x in table[c])
        tied = [x for x in table[c] if x[3] >= top - 1e-9]
        t, p, r, f = tied[len(tied) // 2]                  # middle of the best plateau
        best[c] = round(float(t), 3)
        print(f"{c:10s} best thr {t:.3f}  P {p:.3f} R {r:.3f} F1 {f:.3f}  (n_gt={n_gt[c]})")
    if a.write_thresholds:
        json.dump(best, open(a.write_thresholds, "w"), indent=2)
        print(f"wrote {a.write_thresholds}")


# ============================================================== error analysis
def cmd_diagnose(a):
    gt, ev = load_rows(a.gt), load_rows(a.events)
    _, pairs = match(gt, ev, a.collar, criterion=a.criterion)
    hit_g, hit_p = {id(g) for g, _ in pairs}, {id(p) for _, p in pairs}
    ov = lambda x, y: x["night_id"] == y["night_id"] and x["start_s"] < y["end_s"] and y["start_s"] < x["end_s"]
    conf, kinds, miss = Counter(), Counter(), Counter()
    print("=== FALSE POSITIVES ===")
    for p in sorted(ev, key=lambda e: e["start_s"]):
        if id(p) in hit_p:
            continue
        over = [g for g in gt if ov(p, g)]
        tgt = [g for g in over if g["class"] != D.OTHER]
        if any(g["class"] == p["class"] for g in over):
            kind, why = ("fragment", "extra piece of a matched event") if a.criterion == "overlap" else ("timing", "onset > collar")
        elif tgt:
            kind, why = "confusion", f"overlaps GT {tgt[0]['class']}"
            conf[(tgt[0]["class"], p["class"])] += 1
        elif over:
            kind, why = "distractor", f"non-target sound {over[0]['src_class']}"
            conf[(over[0]["src_class"] + "*", p["class"])] += 1
        else:
            kind, why = "ghost", "no GT event here"
        kinds[(p["class"], kind)] += 1
        if not a.summary:
            print(f"{p['night_id']} {p['start_s']:8.2f}-{p['end_s']:8.2f} {p['class']:9s} conf {p['confidence']:.2f} "
                  f"{p.get('top_label', ''):26s} -> {kind}: {why}")
    print("FP breakdown:", dict(Counter(k for _, k in kinds.elements())))
    for c in sorted({c for c, _ in kinds}):
        print(f"  {c:9s} " + "  ".join(f"{k}={n}" for (cc, k), n in sorted(kinds.items()) if cc == c))
    print("\n=== MISSES ===")
    by_snr = defaultdict(lambda: [0, 0])
    for g in gt:
        if g["class"] == D.OTHER:
            continue
        try:
            lo = float(np.floor(float(g.get("snr_db")) / a.snr_bin) * a.snr_bin)
        except (TypeError, ValueError):
            lo = np.inf
        by_snr[lo][1] += 1
        if id(g) in hit_g:
            by_snr[lo][0] += 1
            continue
        same = [p for p in ev if ov(p, g) and p["class"] == g["class"]]
        other = [p for p in ev if ov(p, g) and p["class"] != g["class"]]
        mk = "late/early onset" if same else f"as {other[0]['class']}" if other else "nothing"
        miss[(g["class"], mk)] += 1
        if not a.summary:
            print(f"{g['night_id']} {g['start_s']:8.2f}-{g['end_s']:8.2f} {g['class']:9s} snr {g.get('snr_db', '?'):>5} "
                  f"{g.get('source_file', ''):22s} -> {mk}")
    print("Miss breakdown:")
    for c in sorted({c for c, _ in miss}):
        print(f"  {c:9s} " + "  ".join(f"{k}={n}" for (cc, k), n in sorted(miss.items()) if cc == c))
    print("\n=== CONFUSIONS (true -> detected; * = non-target sound) ===")
    for (t, d), n in conf.most_common():
        print(f"{t:15s} -> {d:9s} {n}")
    print("\n=== RECALL BY SNR (dB above background) ===")
    for lo in sorted(by_snr):
        h, n = by_snr[lo]
        lab = "?" if np.isinf(lo) else f"{lo:g}..{lo + a.snr_bin:g}"
        print(f"snr {lab:>10s}: {h:3d}/{n:<3d} = {h / n:.2f}")


# ============================================================== audio helpers
def load_16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def trim(x, rel_db=-20.0, above_floor_db=10.0, block=320, smooth=5):
    """Keep only the audible part: smoothed 20 ms level above both (peak + rel_db) and (clip floor + 10 dB).
    Returns (trimmed, offset in samples)."""
    n = len(x) // block
    if n == 0:
        return x, 0
    e = np.mean(x[:n * block].reshape(n, block) ** 2, axis=1)
    e = 10 * np.log10(np.convolve(e, np.ones(smooth) / smooth, mode="same") + 1e-12)
    on = np.where(e > max(e.max() + rel_db, np.percentile(e, 10) + above_floor_db))[0]
    return (x[on[0] * block:(on[-1] + 1) * block], on[0] * block) if len(on) else (x, 0)


def background(kind, n, rng):
    if kind == "pink":                                       # 1/f noise, like a quiet bedroom
        X = np.fft.rfft(rng.standard_normal(n))
        x = np.fft.irfft(X / np.sqrt(np.maximum(np.arange(len(X)), 1.0)), n)
    elif kind == "brown":
        x = np.cumsum(rng.standard_normal(n))
        x -= np.convolve(x, np.ones(SR) / SR, mode="same")
    else:                                                    # a real room recording, looped, unit RMS
        x = load_16k(kind)
        x = np.tile(x, int(np.ceil(n / len(x))))[:n]
        return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9)).astype(np.float32)
    return (x / (np.std(x) + 1e-9)).astype(np.float32)


# ============================================================== test / development nights
def cmd_make_night(a):
    rng = np.random.default_rng(a.seed)
    m = D.DATASET_TO_OURS["esc50"]
    meta = list(csv.DictReader(open(os.path.join(a.esc50, "meta", "esc50.csv"), newline="")))
    clips = [(r["filename"], m[r["category"]], r["category"]) for r in meta if r["category"] in m]
    distr = [(r["filename"], D.OTHER, r["category"]) for r in meta if r["category"] in D.DEV_DISTRACTORS_ESC50]
    n = int(a.minutes * 60 * SR)
    night = background(a.background, n, rng) * 10 ** (a.floor_db / 20)
    rows = []
    for t in np.sort(rng.choice(np.arange(5, a.minutes * 60 - 10, 6.0), size=a.events, replace=False)):
        pool = distr if distr and rng.random() < a.distractor_frac else clips
        fname, cls, cat = pool[rng.integers(len(pool))]
        x, _ = trim(load_16k(os.path.join(a.esc50, "audio", fname)))
        if len(x) < SR // 10:
            continue
        snr = float(rng.choice(a.snrs))
        x = x * 10 ** ((a.floor_db + snr - 10 * np.log10(np.mean(x ** 2) + 1e-12)) / 20)
        t = float(t + rng.uniform(0, 1))
        x = x[:n - int(t * SR)]
        night[int(t * SR):int(t * SR) + len(x)] += x
        rows.append({"night_id": a.night_id, "start_s": round(t, 3), "end_s": round(t + len(x) / SR, 3), "class": cls,
                     "snr_db": snr, "level_db": round(a.floor_db + snr, 2), "source_file": fname, "src_category": cat})
    if np.abs(night).max() > 0.99:
        print(f"warning: clipped, scaled by {0.99 / np.abs(night).max():.3f} (GT levels off by that factor)")
        night *= 0.99 / np.abs(night).max()
    os.makedirs(a.out, exist_ok=True)
    sf.write(os.path.join(a.out, f"{a.night_id}.wav"), night, SR, subtype="PCM_16")
    gt_path = os.path.join(a.out, a.gt_name or f"gt_{a.night_id}.csv")
    with open(gt_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.night_id}.wav ({a.minutes} min, {len(rows)} events) and {gt_path}")


def cmd_merge_gt(a):
    files = sorted(glob.glob(os.path.join(a.folder, "gt_*.csv")))
    rows = [r for f in files for r in csv.DictReader(open(f, newline=""))]
    with open(os.path.join(a.folder, "ground_truth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"merged {len(files)} files, {len(rows)} events -> {a.folder}/ground_truth.csv")


# ============================================================== Person A's ground truth -> ours
def cmd_prepare_gt(a):
    """Add our_class and tighten start/end to the audible part, by redoing A's clip processing
    (make_nights.py: load -> 16 kHz -> trim at peak-40 dB -> cut to max_event_s) and applying our trim()."""
    def a_trim(x, frame=320):
        n = len(x) // frame
        if n == 0:
            return x
        rms = np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1))
        on = np.where(rms > rms.max() * 10 ** (-40 / 20))[0] if rms.max() >= 1e-6 else []
        return x[on[0] * frame:(on[-1] + 1) * frame] if len(on) else x[:0]

    rows, cache, shifts, missing = list(csv.DictReader(open(a.gt, newline=""))), {}, [], 0
    for r in rows:
        r["our_class"] = D.to_our_class(r["class"])
        r["start_s_orig"], r["end_s_orig"] = r["start_s"], r["end_s"]
        if r["our_class"] == D.OTHER and not a.all:
            continue
        path = None
        if r.get("dataset", "ESC-50") == "ESC-50" and a.esc50:
            path = os.path.join(a.esc50, "audio", r["source_file"])
        elif a.urbansound:
            path = next((p for k in range(1, 11) for p in [os.path.join(a.urbansound, "audio", f"fold{k}", r["source_file"])]
                         if os.path.exists(p)), None)
        if not path or not os.path.exists(path):
            missing += 1
            continue
        if path not in cache:
            x = a_trim(load_16k(path))[:int(a.max_event_s * SR)]
            y, off = trim(x)
            cache[path] = (off / SR, len(y) / SR, len(x) / SR)
        off, dur, placed = cache[path]
        s0, e0 = float(r["start_s"]), float(r["end_s"])
        if abs((e0 - s0) - placed) > 0.05:                 # clip was cut short (end of night)
            dur = min(dur, (e0 - s0) - off)
        if dur > 0:
            r["start_s"], r["end_s"] = f"{s0 + off:.3f}", f"{s0 + off + dur:.3f}"
            shifts.append((e0 - s0) - dur)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} events, per class {dict(Counter(r['our_class'] for r in rows).most_common())}")
    if shifts:
        print(f"tightened {len(shifts)} events: mean {np.mean(shifts):.2f} s removed")
    if missing:
        print(f"warning: {missing} source clips not found; their times are unchanged")


# ============================================================== self-test (no TensorFlow)
def cmd_selftest(a):
    """Fake YAMNet with the real framing that 'hears' pure tones; checks chunking, timing, CSV, embeddings."""
    names = [r["display_name"] for r in csv.DictReader(open(a.class_map))]
    ix = {n: i for i, n in enumerate(names)}
    tones = {500: ("Bark", "dog_bark"), 2000: ("Siren", "alarm"), 1000: ("Knock", "door"), 120: ("Snoring", "snoring")}
    freqs, proj = np.fft.rfftfreq(D.WIN, 1 / SR), np.random.default_rng(0).standard_normal((D.WIN // 2 + 1, 1024)) / 100

    def fake(x):
        nf = 1 + int(np.ceil(max(0, len(x) - D.WIN) / D.HOP))
        x = np.pad(x, (0, (nf - 1) * D.HOP + D.WIN - len(x)))
        S, E = np.zeros((nf, len(names)), np.float32), np.zeros((nf, 1024), np.float32)
        for i in range(nf):
            spec = np.abs(np.fft.rfft(x[i * D.HOP:i * D.HOP + D.WIN] * np.hanning(D.WIN))) ** 2
            for f, (lab, _) in tones.items():
                S[i, ix[lab]] = min(1.0, 1.2 * spec[(freqs > f - 15) & (freqs < f + 15)].sum() / (spec.sum() + 1e-12))
            E[i] = np.log1p(spec) @ proj
        return S, E

    tmp, rng = tempfile.mkdtemp(), np.random.default_rng(42)
    try:
        os.makedirs(f"{tmp}/n")
        gt = []
        for nid, minutes, sr, ch in (("night_01", 20, 16000, 1), ("night_02", 8, 44100, 2)):
            x = rng.standard_normal((int(minutes * 60 * sr), ch)).astype(np.float32) * 10 ** (-50 / 20)
            t = 4.3
            while t < minutes * 60 - 8:
                f = list(tones)[len(gt) % 4]
                dur = float(rng.uniform(1, 5))
                i0, i1 = int(t * sr), int((t + dur) * sr)
                x[i0:i1] += (np.sin(2 * np.pi * f * np.arange(i1 - i0) / sr) * np.sqrt(2)
                             * 10 ** ((-50 + rng.choice([0, 5, 10, 20])) / 20))[:, None].astype(np.float32)
                gt.append({"night_id": nid, "start_s": t, "end_s": t + dur, "class": tones[f][1], "confidence": 1.0})
                t += dur + float(rng.uniform(6, 30))
            sf.write(f"{tmp}/n/{nid}.wav", x if ch > 1 else x[:, 0], sr, subtype="FLOAT")
        whole = load_16k(f"{tmp}/n/night_01.wav")
        fr = D.run_night(f"{tmp}/n/night_01.wav", fake, chunk=64)
        assert np.allclose(fr["scores"], fake(whole)[0], atol=1e-5), "chunked != whole-file inference"
        print(f"OK chunked inference == whole file ({len(fr['scores'])} frames)")
        out = D.main(["--nights", f"{tmp}/n", "--out", f"{tmp}/o", "--chunk-frames", "64", "--thresholds", "none"],
                     run_fn=fake, names=names)
        ev = load_rows(out)
        assert np.load(os.path.join(f"{tmp}/o", ev[0]["embedding_file"])).shape == (1024,)
        stats, pairs = match(gt, ev, criterion="onset")
        report(stats, pairs)
        assert sum(s["tp"] for s in stats.values()) >= 0.9 * len(gt), "too many misses"
        print("ALL TESTS PASSED")
    finally:
        shutil.rmtree(tmp)


# ============================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "diagnose", "sweep"):
        p = sub.add_parser(name)
        p.add_argument("--gt", required=True)
        p.add_argument("--criterion", choices=["overlap", "onset"], default="overlap")
        p.add_argument("--collar", type=float, default=1.0)
        if name != "sweep":
            p.add_argument("--events", required=True)
        if name == "score":
            p.add_argument("--nights", nargs="*")
        if name == "diagnose":
            p.add_argument("--summary", action="store_true", help="counts only")
            p.add_argument("--snr-bin", type=float, default=5.0)
        if name == "sweep":
            p.add_argument("--frames", required=True)
            p.add_argument("--nights", nargs="*")
            p.add_argument("--write-thresholds")
            D.add_config_args(p)
    p = sub.add_parser("make-night")
    p.add_argument("--esc50", required=True)
    p.add_argument("--out", default="data/dev_nights")
    p.add_argument("--night-id", default="dev_01")
    p.add_argument("--gt-name", help="default gt_<night-id>.csv (merge with: evaluate.py merge-gt)")
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--events", type=int, default=150)
    p.add_argument("--floor-db", type=float, default=-50.0)
    p.add_argument("--background", default="pink", help="pink | brown | room_recording.wav")
    p.add_argument("--snrs", type=float, nargs="+", default=[-5, 0, 5, 10, 15, 20])
    p.add_argument("--distractor-frac", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("merge-gt")
    p.add_argument("folder")
    p = sub.add_parser("prepare-gt")
    p.add_argument("--gt", required=True)
    p.add_argument("--esc50")
    p.add_argument("--urbansound")
    p.add_argument("--out", required=True)
    p.add_argument("--max-event-s", type=float, default=5.0)
    p.add_argument("--all", action="store_true", help="also tighten non-target events")
    p = sub.add_parser("selftest")
    p.add_argument("--class-map", default=os.path.join(D.HERE, "yamnet_class_map.csv"))
    a = ap.parse_args()
    {"score": cmd_score, "diagnose": cmd_diagnose, "sweep": cmd_sweep, "make-night": cmd_make_night,
     "merge-gt": cmd_merge_gt, "prepare-gt": cmd_prepare_gt, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
