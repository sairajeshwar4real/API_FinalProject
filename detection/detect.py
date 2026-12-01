"""Night-sound event detection with YAMNet (Person B).

    python detection/detect.py --nights generator/out/nights --out detection/output

1. YAMNet (16 kHz, 0.975 s windows every 0.48 s) runs over each night in chunks -> 521 AudioSet scores,
   a 1024-d embedding per frame, plus a 20 ms loudness track. Cached in OUT/frames/<night>.npz.
2. AudioSet scores -> our 6 classes (max over the mapped labels), then per class: rejection of frames
   where a specific non-target sound wins, one class per frame, hysteresis thresholds, merging of
   close detections, start/end refinement on the loudness track, cross-class suppression (NMS).
3. Writes OUT/events.csv (night_id, start_s, end_s, class, confidence, level_db, embedding_file,
   event_id, snr_db, top_label, frame_start, frame_end) and one embedding .npy per event.

Defaults are the final, tuned configuration; switch steps off with --no-reject, --no-nms, etc.
Rerunning with other options reuses the cache (seconds); --recompute reruns YAMNet.
"""
import argparse, csv, glob, json, os, sys
from dataclasses import dataclass, field
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))

# ============================================================== classes
CLASSES = ["traffic", "voices", "alarm", "dog_bark", "snoring", "door"]
OTHER = "other"

# ESC-50 / UrbanSound8K labels used for each class in test nights (car_horn -> alarm, door = knocks only)
DATASET_TO_OURS = {
    "esc50": {"engine": "traffic", "train": "traffic", "airplane": "traffic", "helicopter": "traffic",
              "laughing": "voices", "crying_baby": "voices", "car_horn": "alarm", "siren": "alarm",
              "clock_alarm": "alarm", "dog": "dog_bark", "snoring": "snoring", "door_wood_knock": "door"},
    "urbansound8k": {"engine_idling": "traffic", "children_playing": "voices", "car_horn": "alarm",
                     "siren": "alarm", "dog_bark": "dog_bark"},
}
# Person A's 23 generator classes -> ours; everything else is a non-target ("other") sound
GT_TO_OURS = {"engine": "traffic", "train": "traffic", "airplane": "traffic", "helicopter": "traffic",
              "laughing": "voices", "crying_baby": "voices", "children": "voices", "alarm": "alarm",
              "siren": "alarm", "car_horn": "alarm", "dog": "dog_bark", "snoring": "snoring", "door_knock": "door"}
# ESC-50 categories A does not use: distractors for our development nights
DEV_DISTRACTORS_ESC50 = [
    "pig", "cow", "frog", "hen", "insects", "sheep", "crow", "sea_waves", "crackling_fire", "crickets",
    "chirping_birds", "water_drops", "pouring_water", "clapping", "breathing", "brushing_teeth",
    "drinking_sipping", "mouse_click", "keyboard_typing", "can_opening", "washing_machine", "clock_tick",
    "glass_breaking", "chainsaw", "church_bells", "fireworks", "hand_saw"]


def to_our_class(name):
    return name if name in CLASSES else GT_TO_OURS.get(name, OTHER)


# YAMNet (AudioSet) display names counted as each class
YAMNET_TO_OURS = {
    "traffic": ["Vehicle", "Motor vehicle (road)", "Car", "Car passing by", "Traffic noise, roadway noise",
                "Truck", "Bus", "Motorcycle", "Engine", "Idling", "Engine starting",
                "Accelerating, revving, vroom", "Light engine (high frequency)", "Medium engine (mid frequency)",
                "Heavy engine (low frequency)", "Tire squeal", "Skidding", "Rail transport", "Train",
                "Train whistle", "Train horn", "Railroad car, train wagon", "Train wheels squealing",
                "Subway, metro, underground", "Aircraft", "Aircraft engine", "Jet engine", "Propeller, airscrew",
                "Helicopter", "Fixed-wing aircraft, airplane"],
    "voices": ["Speech", "Child speech, kid speaking", "Conversation", "Babbling", "Shout", "Yell",
               "Children shouting", "Screaming", "Whispering", "Laughter", "Baby laughter", "Belly laugh",
               "Crying, sobbing", "Baby cry, infant cry", "Chatter", "Hubbub, speech noise, speech babble",
               "Children playing", "Giggle", "Snicker", "Chuckle, chortle", "Whimper", "Wail, moan"],
    "alarm": ["Alarm", "Alarm clock", "Siren", "Civil defense siren", "Emergency vehicle", "Police car (siren)",
              "Ambulance (siren)", "Fire engine, fire truck (siren)", "Buzzer", "Smoke detector, smoke alarm",
              "Fire alarm", "Car alarm", "Beep, bleep", "Telephone bell ringing", "Ringtone",
              "Vehicle horn, car horn, honking", "Air horn, truck horn", "Toot"],
    "dog_bark": ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)", "Canidae, dogs, wolves"],
    "snoring": ["Snoring", "Snort"],
    "door": ["Door", "Knock", "Slam", "Sliding door", "Cupboard open or close"],
}
# ambience / parent labels: never veto a detection in the rejection step
NEUTRAL_LABELS = {
    "Silence", "Noise", "Environmental noise", "Static", "Mains hum", "Hum", "White noise", "Pink noise",
    "Inside, small room", "Inside, large room or hall", "Inside, public space", "Outside, urban or manmade",
    "Outside, rural or natural", "Echo", "Reverberation", "Sound effect", "Rumble", "Wind noise (microphone)",
    "Animal", "Domestic animals, pets", "Breathing", "Wood", "Tap", "Thump, thud"}
DEFAULT_THRESHOLDS = {"traffic": 0.2, "voices": 0.2, "alarm": 0.2, "dog_bark": 0.2, "snoring": 0.15, "door": 0.15}

# ============================================================== YAMNet over long files
SR, WIN, HOP, RMS_BLOCK = 16000, 15600, 7680, 320          # frame i covers [i*0.48, i*0.48+0.975] s
WIN_S, HOP_S, RMS_HOP_S = WIN / SR, HOP / SR, RMS_BLOCK / SR


def load_yamnet(handle="https://tfhub.dev/google/yamnet/1"):
    import tensorflow as tf, tensorflow_hub as hub
    model = hub.load(handle)
    names = [r["display_name"] for r in csv.DictReader(open(model.class_map_path().numpy().decode()))]

    def run(wave):
        s, e, _ = model(tf.constant(wave, dtype=tf.float32))
        return s.numpy(), e.numpy()
    return run, names


def read_16k(f, start, n):
    """n samples of the 16 kHz timeline from an open SoundFile (any rate/channels), zero-padded."""
    sr = f.samplerate
    a = start if sr == SR else int(np.floor(start * sr / SR))
    m = n if sr == SR else int(np.ceil((start + n) * sr / SR)) + 1 - a
    f.seek(min(a, f.frames))
    x = f.read(m, dtype="float32", always_2d=True).mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)


def rms_track(x):
    n = len(x) // RMS_BLOCK
    return (10 * np.log10(np.mean(x[:n * RMS_BLOCK].reshape(n, RMS_BLOCK) ** 2, axis=1) + 1e-12)).astype(np.float32)


def run_night(path, run, chunk=256):
    """Chunks start on the hop grid, so the result equals one call on the whole file."""
    with sf.SoundFile(path) as f:
        n16 = int(round(f.frames * SR / f.samplerate))
        need, start, S, E, R = WIN + (chunk - 1) * HOP, 0, [], [], []
        while start < n16:
            full = n16 - start >= need
            x = read_16k(f, start, need if full else n16 - start)
            s, e = run(x)
            if full:
                s, e, x = s[:chunk], e[:chunk], x[:chunk * HOP]
            S.append(s), E.append(e), R.append(rms_track(x))
            start = start + chunk * HOP if full else n16
            print(f"\r  {start / SR / 60:.1f} / {n16 / SR / 60:.1f} min", end="", file=sys.stderr)
    print(file=sys.stderr)
    return dict(scores=np.concatenate(S), embeddings=np.concatenate(E), rms_db=np.concatenate(R),
                duration_s=n16 / SR)


# ============================================================== frames -> events
@dataclass
class Config:
    thresholds: dict = None
    hysteresis: float = 0.75                     # frames stay active down to hysteresis * threshold
    max_gap_s: float = 1.0                       # merge same-class detections closer than this ...
    class_gaps: dict = field(default_factory=lambda: {"snoring": 3.0, "voices": 2.0, "dog_bark": 2.0})
    refine: bool = True                          # snap start/end to the 20 ms loudness track
    refine_margin_db: float = 6.0
    refine_search_s: float = 0.5
    reject: bool = True                          # drop frames where a specific non-target label wins
    exclusive: bool = True                       # one class per frame
    nms: bool = True                             # drop events mostly covered by a stronger other class
    nms_overlap: float = 0.5

    def thr(self, c):
        return float((self.thresholds or DEFAULT_THRESHOLDS).get(c, DEFAULT_THRESHOLDS[c]))


def detect_events(fr, names, cfg=None):
    """fr: scores [N,521], rms_db [M], optional embeddings [N,1024]. Returns (events, noise floor dBFS)."""
    cfg = cfg or Config()
    idx = {n: i for i, n in enumerate(names)}
    cmap = {c: np.array([idx[n] for n in YAMNET_TO_OURS[c] if n in idx]) for c in CLASSES}
    raw, rms, emb = fr["scores"], fr["rms_db"], fr.get("embeddings")
    S = np.stack([raw[:, cmap[c]].max(axis=1) for c in CLASSES], axis=1)
    thr = np.array([cfg.thr(c) for c in CLASSES])
    if cfg.reject:
        ours = {n for v in YAMNET_TO_OURS.values() for n in v}
        nt = [i for i, n in enumerate(names) if n not in ours and n not in NEUTRAL_LABELS]
        S = np.where(raw[:, nt].max(axis=1, keepdims=True) > S, 0.0, S)
    if cfg.exclusive:
        S = np.where(np.arange(len(CLASSES)) == (S / thr).argmax(axis=1)[:, None], S, 0.0)
    floor = float(np.median(rms)) if len(rms) else 0.0

    def level(s, e):
        seg = rms[int(s / RMS_HOP_S):max(int(np.ceil(e / RMS_HOP_S)), int(s / RMS_HOP_S) + 1)]
        return float(10 * np.log10(np.mean(10 ** (seg / 10)))) if len(seg) else float("nan")

    def refine(s, e):
        a, b = max(0, int((s - cfg.refine_search_s) / RMS_HOP_S)), min(len(rms), int(np.ceil((e + cfg.refine_search_s) / RMS_HOP_S)))
        if b <= a:
            return s, e
        k = min(5, b - a)                                   # 100 ms smoothing
        seg = 10 * np.log10(np.convolve(10 ** (rms[a:b] / 10), np.ones(k) / k, mode="same") + 1e-12)
        on = np.where(seg > floor + cfg.refine_margin_db)[0]
        if not len(on):
            return s, e
        s2, e2 = (a + on[0]) * RMS_HOP_S, (a + on[-1] + 1) * RMS_HOP_S
        return (s, e) if e2 <= s or s2 >= e else (s2, e2)

    events = []
    for k, c in enumerate(CLASSES):
        s = S[:, k]
        d = np.diff(np.concatenate([[0], (s >= cfg.hysteresis * thr[k]).astype(np.int8), [0]]))
        gap = int(round(cfg.class_gaps.get(c, cfg.max_gap_s) / HOP_S))
        runs = []
        for r in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            if runs and r[0] - runs[-1][1] - 1 <= gap:
                runs[-1] = (runs[-1][0], r[1])
            else:
                runs.append(r)
        for i0, i1 in runs:
            peak = float(s[i0:i1 + 1].max())
            if peak < thr[k]:
                continue
            st, en = max(0.0, i0 * HOP_S + WIN_S / 2 - HOP_S / 2), i1 * HOP_S + WIN_S / 2 + HOP_S / 2
            if cfg.refine:
                st, en = refine(st, en)
            sub = raw[i0:i1 + 1][:, cmap[c]]
            lv = level(st, en)
            ev = dict(cls=c, start_s=st, end_s=en, confidence=peak, level_db=lv, snr_db=lv - floor,
                      frame_start=int(i0), frame_end=int(i1), top_label=names[cmap[c][sub.max(axis=0).argmax()]])
            if emb is not None:
                ev["embedding"] = emb[i0:i1 + 1].mean(axis=0).astype(np.float32)
            events.append(ev)
    if cfg.nms:                                             # strength = confidence / class threshold
        kept = []
        for e in sorted(events, key=lambda e: e["confidence"] / cfg.thr(e["cls"]), reverse=True):
            cov = sum(max(0.0, min(e["end_s"], o["end_s"]) - max(e["start_s"], o["start_s"]))
                      for o in kept if o["cls"] != e["cls"])
            if cov / max(e["end_s"] - e["start_s"], 1e-6) < cfg.nms_overlap:
                kept.append(e)
        events = kept
    for e in events:
        e["class"] = e.pop("cls")
    return sorted(events, key=lambda e: (e["start_s"], e["class"])), floor


# ============================================================== cache + CLI
def load_frames(path):
    z = np.load(path)
    fr = {k: (z[k].astype(np.float32) if k in ("scores", "embeddings") else z[k]) for k in z.files}
    return fr, [str(n) for n in fr.pop("class_names")]


def config_from_args(a):
    thresholds = json.load(open(a.thresholds)) if a.thresholds and os.path.exists(a.thresholds) else None
    gaps = {c: float(v) for c, v in (x.split("=") for x in a.class_gap)}
    return Config(thresholds=thresholds, hysteresis=a.hysteresis, max_gap_s=a.max_gap, class_gaps=gaps,
                  refine=a.refine, reject=a.reject, exclusive=a.exclusive, nms=a.nms)


def add_config_args(p):
    p.add_argument("--thresholds", default=os.path.join(HERE, "thresholds.json"), help="JSON {class: threshold}")
    p.add_argument("--hysteresis", type=float, default=0.75)
    p.add_argument("--max-gap", type=float, default=1.0)
    p.add_argument("--class-gap", nargs="*", default=["snoring=3", "voices=2", "dog_bark=2"], metavar="CLASS=SEC")
    for flag in ("refine", "reject", "exclusive", "nms"):
        p.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction, default=True)


def main(argv=None, run_fn=None, names=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nights", required=True, help="folder of night_XX.wav (or one file)")
    p.add_argument("--out", default="detection/output")
    p.add_argument("--events-name", default="events.csv")
    p.add_argument("--model", default="https://tfhub.dev/google/yamnet/1", help="TF-Hub handle or SavedModel dir")
    p.add_argument("--chunk-frames", type=int, default=256)
    p.add_argument("--recompute", action="store_true", help="ignore cached frames, rerun YAMNet")
    add_config_args(p)
    a = p.parse_args(argv)
    cfg = config_from_args(a)
    paths = [a.nights] if os.path.isfile(a.nights) else sorted(
        f for ext in ("wav", "flac", "WAV", "FLAC") for f in glob.glob(os.path.join(a.nights, f"*.{ext}")))
    if not paths:
        sys.exit(f"no audio files found in {a.nights}")
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)

    rows = []
    for path in paths:
        nid = os.path.splitext(os.path.basename(path))[0]
        cache = os.path.join(a.out, "frames", f"{nid}.npz")
        if a.recompute or not os.path.exists(cache):
            if run_fn is None:
                print("loading YAMNet ...", file=sys.stderr)
                run_fn, names = load_yamnet(a.model)
            print(f"[{nid}] running YAMNet", file=sys.stderr)
            fr = run_night(path, run_fn, a.chunk_frames)
            np.savez(cache, scores=fr["scores"].astype(np.float16), embeddings=fr["embeddings"].astype(np.float16),
                     rms_db=fr["rms_db"], duration_s=fr["duration_s"], class_names=np.array(names))
        fr, cnames = load_frames(cache)
        events, floor = detect_events(fr, cnames, cfg)
        print(f"[{nid}] {float(fr['duration_s']) / 3600:.2f} h, floor {floor:.1f} dBFS, {len(events)} events",
              file=sys.stderr)
        emb_dir = os.path.join(a.out, "embeddings", nid)
        os.makedirs(emb_dir, exist_ok=True)
        for old in glob.glob(os.path.join(emb_dir, "*.npy")):
            os.remove(old)
        for n, e in enumerate(events):
            rel = f"embeddings/{nid}/{nid}_e{n:04d}.npy"
            np.save(os.path.join(a.out, rel), e["embedding"])
            rows.append(dict(night_id=nid, start_s=f"{e['start_s']:.3f}", end_s=f"{e['end_s']:.3f}",
                             **{"class": e["class"]}, confidence=f"{e['confidence']:.4f}",
                             level_db=f"{e['level_db']:.2f}", embedding_file=rel, event_id=len(rows) + 1,
                             snr_db=f"{e['snr_db']:.2f}", top_label=e["top_label"],
                             frame_start=e["frame_start"], frame_end=e["frame_end"]))
    out_csv = os.path.join(a.out, a.events_name)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["night_id", "start_s", "end_s", "class", "confidence", "level_db",
                                          "embedding_file", "event_id", "snr_db", "top_label", "frame_start",
                                          "frame_end"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} events -> {out_csv}", file=sys.stderr)
    return out_csv


if __name__ == "__main__":
    main()
