"""Night sound event dashboard (Person C).   streamlit run index/app.py   [-- --db index/events.db]

Tabs: Timeline (one night, filters, ground truth underneath, event table) · Event & similar sounds (play an
event, top-k most similar sounds over all nights) · Record / upload (record in the browser or upload a file:
YAMNet runs live, shows the detected events and the most similar sounds in the index) · Overview.
"""
import io, json, os, sys, tempfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "detection")]
import detect as D  # noqa: E402
from eventindex import EventIndex  # noqa: E402

CLASSES = D.CLASSES
COLORS = {"traffic": "#257de0", "voices": "#f47230", "alarm": "#00b894", "dog_bark": "#f2a600",
          "snoring": "#ee7fac", "door": "#008a17"}                 # fixed order, validated palette
GREY, LIGHT, TEXT2 = "#8a8a8a", "#cfcfcf", "#6b6b6b"
WIDE = {"width": "stretch"} if tuple(map(int, st.__version__.split(".")[:2])) >= (1, 46) else {"use_container_width": True}
LAYOUT = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=40),
              legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=TEXT2)))
fmt = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:04.1f}"


def bars(fig, y, df, color, name, width, hover, data):
    if len(df):
        fig.add_trace(go.Bar(y=y, base=df.start_s / 60, x=np.maximum((df.end_s - df.start_s) / 60, df.attrs["min_w"]),
                             orientation="h", width=width, marker=dict(color=color, line=dict(width=0)), name=name,
                             customdata=np.stack(data, axis=1), hovertemplate=hover + "<extra></extra>"))


def timeline(ev, gt, t0, t1, show_gt=True, height=360):
    """x = minutes, one row per class; ground truth (grey) under each row, non-target sounds in an extra row."""
    fig, ypos, mw = go.Figure(), {c: len(CLASSES) - 1 - i for i, c in enumerate(CLASSES)}, max((t1 - t0) / 60 / 400, 0.02)
    show_gt = show_gt and len(gt) > 0
    if show_gt:
        g, o = gt[gt["class"].isin(CLASSES)].copy(), gt[gt["class"] == "other"].copy()
        g.attrs["min_w"] = o.attrs["min_w"] = mw
        bars(fig, [ypos[c] - 0.22 for c in g["class"]], g, GREY, "ground truth", 0.26,
             "ground truth: %{customdata[0]}<br>start %{customdata[1]}", [g.src_class, g.start_s.map(fmt)])
        bars(fig, [-1.0] * len(o), o, LIGHT, "non-target sound (ground truth)", 0.4,
             "non-target: %{customdata[0]}<br>start %{customdata[1]}", [o.src_class, o.start_s.map(fmt)])
    for c in CLASSES:
        d = ev[ev["class"] == c].copy()
        d.attrs["min_w"] = mw
        bars(fig, [ypos[c] + (0.12 if show_gt else 0)] * len(d), d, COLORS[c], c, 0.34 if show_gt else 0.5,
             f"<b>{c}</b> #%{{customdata[0]}}<br>start %{{customdata[1]}}<br>confidence %{{customdata[2]:.2f}}"
             "<br>YAMNet: %{customdata[3]}", [d.event_id, d.start_s.map(fmt), d.confidence, d.top_label.fillna("")])
    other_row = show_gt and (gt["class"] == "other").any()
    fig.update_layout(barmode="overlay", height=height, **LAYOUT, hoverlabel=dict(bgcolor="white", font_color="#222"),
                      xaxis=dict(title="minutes", range=[t0 / 60, t1 / 60], gridcolor="rgba(128,128,128,0.15)", color=TEXT2),
                      yaxis=dict(tickvals=list(ypos.values()) + ([-1] if other_row else []),
                                 ticktext=list(ypos) + (["other (GT)"] if other_row else []), showgrid=False, color=TEXT2))
    return fig


def play(y, sr):
    st.audio(y, sample_rate=sr) if y is not None else st.caption("audio not available")


def similar_list(idx, sim):
    if sim.empty:
        st.info("No embeddings in the index.")
    for _, r in sim.iterrows():
        with st.container(border=True):
            a, b = st.columns([1.4, 1])
            a.markdown(f"**#{int(r.event_id)} · {r['class']}** · similarity {r.similarity:.2f}  \n"
                       f"{r.night_id} at {fmt(r.start_s)} · conf {r.confidence:.2f} · {r.top_label or ''}")
            with b:
                play(*idx.audio(int(r.event_id)))


@st.cache_resource
def load_index(db):
    return EventIndex(db)


@st.cache_resource(show_spinner="Loading YAMNet …")
def yamnet():
    return D.load_yamnet()


@st.cache_data(show_spinner="Running YAMNet …", max_entries=20)
def analyse(data, lenient):
    """Decode any audio, run the full detector on it. Returns everything the tab needs (no model objects)."""
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, y.mean(axis=1), sr)
    run, names = yamnet()
    fr = D.run_night(f.name, run)
    os.remove(f.name)
    th = os.path.join(D.HERE, "thresholds.json")
    cfg = D.Config(reject=False) if lenient else D.Config(thresholds=json.load(open(th)) if os.path.exists(th) else None)
    events, _ = D.detect_events(fr, names, cfg)
    mean = fr["scores"].mean(axis=0)
    with sf.SoundFile(io.BytesIO(data)) as s:
        clip = D.read_16k(s, 0, int(round(s.frames * D.SR / s.samplerate)))
    return dict(events=events, clip=clip, clip_emb=fr["embeddings"].mean(axis=0), duration=float(fr["duration_s"]),
                top=[(names[i], float(mean[i])) for i in np.argsort(-mean)[:5]])


def main():
    st.set_page_config(page_title="Night sound events", layout="wide")
    db = sys.argv[sys.argv.index("--db") + 1] if "--db" in sys.argv else "index/events.db"
    if not os.path.exists(db):
        st.error(f"`{db}` not found. Build it first: `python index/eventindex.py build --gt data/ground_truth_ours.csv`")
        st.stop()
    idx = load_index(db)
    nights = idx.nights.night_id.tolist()
    st.title("Night sound events")
    st.caption(f"{len(idx.events)} detected events in {len(nights)} nights · classes: {', '.join(CLASSES)} · index: `{db}`")

    f1, f2, f3, f4 = st.columns([1.1, 2.4, 1.2, 1.6])               # filters: one row, apply to Timeline/Overview
    night = f1.selectbox("Night", nights, key="night")
    classes = f2.multiselect("Classes", CLASSES, default=CLASSES, key="classes") or CLASSES
    min_conf = f3.slider("Min. confidence", 0.0, 1.0, 0.0, 0.05, key="min_conf")
    lv = idx.events.level_db.dropna()
    lo, hi = (float(np.floor(lv.min())), float(np.ceil(lv.max()))) if len(lv) else (-90.0, 0.0)
    level = f4.slider("Loudness (dBFS)", lo, max(hi, lo + 1), (lo, max(hi, lo + 1)), 1.0, key="level")
    dur = idx.nights.set_index("night_id").duration_s.get(night)
    dur = float(dur) if pd.notna(dur) else float(idx.events.end_s.max())
    t0, t1 = (60 * t for t in st.slider("Time window (minutes)", 0.0, float(np.ceil(dur / 60)),
                                          (0.0, float(np.ceil(dur / 60))), 0.5, key="trange"))
    ev = idx.query([night], classes, t0, t1, min_conf, *level)
    gt = idx.gt_for([night], t0, t1)
    tl, te, tr, to = st.tabs(["Timeline", "Event & similar sounds", "Record / upload", "Overview"])

    with tl:
        show_gt = st.toggle("Show ground truth", value=not gt.empty, disabled=gt.empty, key="show_gt")
        for col, (lab, val) in zip(st.columns(len(CLASSES) + 1),
                                   [("events", len(ev))] + [(c, int((ev["class"] == c).sum())) for c in CLASSES]):
            col.metric(lab, val)
        st.plotly_chart(timeline(ev, gt, t0, t1, show_gt), **WIDE)
        st.markdown("**Events**: select a row, then open *Event & similar sounds*")
        table = ev[["event_id", "start_s", "end_s", "class", "confidence", "level_db", "snr_db", "top_label"]].copy()
        table.insert(1, "time", table.start_s.map(fmt))
        try:
            sel = st.dataframe(table, hide_index=True, height=280, on_select="rerun", selection_mode="single-row",
                               key="evtable", **WIDE)
            if sel and sel.selection.rows:
                st.session_state["selected_event"] = int(table.iloc[sel.selection.rows[0]].event_id)
        except TypeError:                                         # Streamlit without row selection
            st.dataframe(table, hide_index=True, height=280, **WIDE)
        st.download_button("Download these events (CSV)", table.to_csv(index=False), f"{night}_events.csv")

    with te:
        ids = idx.events.event_id.tolist()
        eid = st.number_input("Event id", int(min(ids)), int(max(ids)),
                              int(st.session_state.get("selected_event", ev.event_id.iloc[0] if len(ev) else ids[0])),
                              key="eid_input")
        if eid not in idx.by_id.index:
            st.warning(f"No event {eid}.")
        else:
            e, (c1, c2) = idx.event(eid), st.columns([1, 1.3])
            with c1:
                st.subheader(f"#{int(e.event_id)} · {e['class']}")
                st.markdown(f"- night **{e.night_id}**, {fmt(e.start_s)} – {fmt(e.end_s)} ({e.duration_s:.1f} s)\n"
                            f"- confidence **{e.confidence:.2f}**, YAMNet label *{e.top_label or '-'}*\n"
                            f"- loudness {e.level_db:.1f} dBFS" + (f", {e.snr_db:.1f} dB above background" if pd.notna(e.snr_db) else ""))
                play(*idx.audio(int(e.event_id)))
                g = idx.gt_for([e.night_id], e.start_s, e.end_s)
                if not idx.gt.empty:
                    st.caption("ground truth here: " + (", ".join(f"{r.src_class} ({r['class']})" for _, r in g.iterrows())
                                                        if len(g) else "nothing (false alarm)"))
            with c2:
                st.subheader("Find similar sounds")
                s1, s2, s3 = st.columns(3)
                similar_list(idx, idx.similar(eid, s1.slider("How many", 1, 20, 5, key="k"),
                                              s2.checkbox("Same class only", key="same"),
                                              s3.checkbox("Other nights only", key="othern")))

    with tr:
        st.markdown("Record a sound or upload a recording. The detector runs on it right away, and the index "
                    "finds the most similar sounds in all nights.")
        r1, r2 = st.columns(2)
        rec = r1.audio_input("Record (microphone)", key="rec") if hasattr(st, "audio_input") else None
        up = r2.file_uploader("…or upload audio", type=["wav", "flac", "ogg", "mp3"], key="upload")
        lenient = st.checkbox("Lenient detection (default thresholds, no rejection): helps for short phone/laptop "
                              "recordings", key="lenient")
        src = rec or up
        if src is not None:
            res = analyse(src.getvalue(), lenient)
            st.markdown("**YAMNet hears (whole recording):** " + " · ".join(f"{n} {s:.2f}" for n, s in res["top"]))
            evs = pd.DataFrame([{k: v for k, v in e.items() if k != "embedding"} for e in res["events"]])
            if evs.empty:
                st.info("No event of our 6 classes detected; similar sounds are searched for the whole recording.")
            else:
                evs.insert(0, "event_id", range(1, len(evs) + 1))
                evs["duration_s"] = evs.end_s - evs.start_s
                st.plotly_chart(timeline(evs, idx.gt.iloc[0:0], 0, res["duration"], False, 300), **WIDE)
                st.dataframe(evs[["event_id", "start_s", "end_s", "class", "confidence", "level_db", "top_label"]]
                             .round(3), hide_index=True, **WIDE)
            opts = ["whole recording"] + [f"#{i + 1} {e['class']} at {e['start_s']:.1f} s" for i, e in enumerate(res["events"])]
            q = st.selectbox("Find sounds similar to", opts, index=min(1, len(opts) - 1), key="live_q")
            c1, c2 = st.columns([1, 1.3])
            with c1:
                if q == opts[0]:
                    vec, y = res["clip_emb"], res["clip"]
                else:
                    e = res["events"][opts.index(q) - 1]
                    vec, y = e["embedding"], res["clip"][max(0, int((e["start_s"] - 0.3) * D.SR)):int((e["end_s"] + 0.3) * D.SR)]
                st.subheader(q)
                play(y, D.SR)
            with c2:
                st.subheader("Most similar sounds in the nights")
                similar_list(idx, idx.similar_to(vec, st.slider("How many", 1, 20, 5, key="live_k")))

    with to:
        bins = np.arange(0, max(dur, 600) + 600, 600)
        fig = go.Figure([go.Bar(x=bins[:-1] / 60 + 5, y=np.histogram(ev[ev["class"] == c].start_s, bins)[0], name=c,
                                marker=dict(color=COLORS[c], line=dict(width=0)), hovertemplate=f"{c}: %{{y}}<extra></extra>")
                         for c in CLASSES])
        fig.update_layout(barmode="stack", bargap=0.15, height=280, **LAYOUT,
                          xaxis=dict(title="minutes (10-minute bins)", color=TEXT2),
                          yaxis=dict(title="events", gridcolor="rgba(128,128,128,0.15)", color=TEXT2))
        st.markdown(f"**Events per 10 minutes, {night}** (current filters)")
        st.plotly_chart(fig, **WIDE)
        st.markdown("**Events per class and night** (all events)")
        st.dataframe(pd.crosstab(idx.events.night_id, idx.events["class"]).reindex(columns=CLASSES, fill_value=0)
                     .assign(total=lambda d: d.sum(axis=1)), **WIDE)
        if not idx.gt.empty:
            st.markdown("**Ground truth per class and night** (`other` = non-target sounds)")
            g = pd.crosstab(idx.gt.night_id, idx.gt["class"])
            st.dataframe(g[[c for c in CLASSES + ["other"] if c in g.columns]], **WIDE)


main()
