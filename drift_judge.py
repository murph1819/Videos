#!/usr/bin/env python3
"""Find and rank the GOOD drifts in a stream, the way drift judges score them.

driving_finder.py finds driving highlights in general. This script looks only at
drifting and grades each slide on the criteria Formula Drift / Drift Masters
judges use:

  angle      how far sideways the car gets (the biggest factor)
  commitment how long the angle is held - a 3s slide beats a half-second flick
  speed      how fast the car is still travelling while sideways
  fluidity   steady angle with no bobbles (angle dropping and grabbing back)
  transitions flicking from one direction straight into the other

and throws out any slide that ends in a crash, spin-out or wall hit.

How it sees the angle: a small model looks at the car (the middle of the chase
camera) and rates it 0 = straight from behind, 1 = slight angle, 2 = fully
sideways. It was taught from hand-labelled frames in drift_labels.json, using
DINOv2 image features. Camera swing (optical flow) gives speed and turn
direction, so a flick left-to-right counts as a transition.

Usage:
  python3 drift_judge.py https://www.twitch.tv/videos/123456
  python3 drift_judge.py https://www.twitch.tv/videos/123456 --top 12 --sheet
  python3 drift_judge.py https://www.twitch.tv/videos/123456 --from 40:00 --to 65:00
  python3 drift_judge.py https://www.twitch.tv/videos/123456 --review 8   # reel to rate
  python3 drift_judge.py --train      # re-learn after adding labels

Teach it your taste: put whole drifts you liked under "good" and ones you
didn't under "bad" in drift_labels.json ([start, end]), then run --train.
Once it has some, it ranks by YOUR taste (drift_taste.json); --rules goes back
to the judges' rules. --review makes a numbered reel of new drifts to rate.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from driving_finder import _proxy_args, fmt, parse_t, stream_url  # noqa: E402

CACHE = ROOT / "Clips" / "analysis"
LABELS = ROOT / "drift_labels.json"
MODEL = ROOT / "drift_model.json"
TASTE = ROOT / "drift_taste.json"   # learned from your good/bad drifts
FPS = 4                    # motion at 4 frames/s, car model on every 2nd frame
FW, FH = 640, 360          # analysis frame size
CROP = (140, 120, 360, 240)  # x, y, w, h of the car in a 640x360 chase-cam frame
CLASSES = ["0", "1", "2", "x"]   # straight, slight, sideways, no car / not driving
BAD = ["c", "3"]                  # crash or spun round


# ---------------------------------------------------------------- vision
class Car:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        torch.set_num_threads(os.cpu_count() or 4)
        self.torch = torch
        self.m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        self.p = AutoImageProcessor.from_pretrained("facebook/dinov2-small")

    def embed(self, crops):
        from PIL import Image
        ims = [Image.fromarray(c) for c in crops]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(ims), 32):
                h = self.m(**self.p(images=ims[i:i + 32], return_tensors="pt")).last_hidden_state
                out.append(self.torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 768), np.float32)


def crop(frame):
    x, y, w, h = CROP
    return frame[y:y + h, x:x + w]


def frames(src, t0, t1, fps=FPS):
    cmd = ["ffmpeg", "-v", "error", *_proxy_args(), "-ss", str(t0), "-i", src, "-t", str(t1 - t0),
           "-an", "-vf", f"fps={fps},scale={FW}:{FH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = FW * FH * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(FH, FW, 3)
    p.wait()


def grab(src, t):
    f = list(frames(src, t, t + 0.3, fps=4))
    return crop(f[0]) if f else None


# ---------------------------------------------------------------- analysis
def analyse(url, vid, t0=0, t1=None, chunk=240):
    """Per-frame car embedding + camera motion, cached in Clips/analysis/."""
    import cv2
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / (f"{vid}_drift.npz" if not t0 and not t1 else f"{vid}_drift_{int(t0)}_{int(t1)}.npz")
    if out.exists():
        return dict(np.load(out))
    src, dur = stream_url(url, "1080")
    end = t1 or dur
    print(f"> judging drifts in {fmt(t0)}-{fmt(end)} of stream {vid} (cached after this)")
    car = Car()
    T, EMB, YAW, SPD = [], [], [], []
    for a in range(int(t0), int(end), chunk):
        b = min(a + chunk, end)
        fr = list(frames(src, a, b))
        gray = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_RGB2GRAY) for f in fr]
        for i in range(len(fr)):
            if i:
                fl = cv2.calcOpticalFlowFarneback(gray[i - 1], gray[i], None, 0.5, 3, 15, 3, 5, 1.2, 0)
                YAW.append(float(np.median(fl[:45, :, 0])))           # sky/background swing = turning
                SPD.append(float(np.median(np.linalg.norm(fl[60:, :], axis=-1))))  # ground rushing past
            else:
                YAW.append(YAW[-1] if YAW else 0.0)
                SPD.append(SPD[-1] if SPD else 0.0)
            T.append(a + i / FPS)
        e = car.embed([crop(f) for f in fr[::2]])
        EMB.extend(np.repeat(e, 2, 0)[:len(fr)])
        print(f"  {fmt(b)} / {fmt(end)}", flush=True)
    d = dict(t=np.array(T), emb=np.array(EMB, np.float16), yaw=np.array(YAW), spd=np.array(SPD))
    np.savez_compressed(out, **d)
    return d


# ---------------------------------------------------------------- learning
def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    labels = json.loads(LABELS.read_text())
    car = None
    X, Y = [], []
    for vid, info in labels.items():
        if vid.startswith("_"):
            continue
        items = sorted((parse_t(k), v) for k, v in info.get("angle", {}).items())
        print(f"  {vid}: {len(items)} labelled frames")
        cached = CACHE / f"{vid}_drift.npz"
        if cached.exists():   # reuse the analysis: nearest analysed frame to each label
            d = np.load(cached)
            idx = np.clip(np.searchsorted(d["t"], [tv[0] for tv in items]), 0, len(d["t"]) - 1)
            X.append(d["emb"][idx].astype(np.float32))
            Y += [v for _, v in items]
            continue
        car = car or Car()
        src, _ = stream_url(f"https://www.twitch.tv/videos/{vid}", "1080")
        with ThreadPoolExecutor(8) as ex:
            crops = list(ex.map(lambda tv: grab(src, tv[0]), items))
        keep = [k for k, c in enumerate(crops) if c is not None]
        X.append(car.embed([crops[k] for k in keep]))
        Y += [items[k][1] for k in keep]
    # every frame of a drift you rated good/ok is NOT a crash (big angle looks like one)
    for vid, info in labels.items():
        cached = CACHE / f"{vid}_drift.npz"
        if vid.startswith("_") or not cached.exists():
            continue
        d = np.load(cached)
        m = np.zeros(len(d["t"]), bool)
        for a, b in info.get("good", []) + info.get("ok", []):
            m |= (d["t"] >= parse_t(a)) & (d["t"] <= parse_t(b))
        X.append(d["emb"][m][::2].astype(np.float32))
        Y += ["driving"] * len(X[-1])
    X, Y = np.concatenate(X), np.array(Y)
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    m = np.isin(Y, CLASSES)
    ang = LogisticRegression(C=0.01, max_iter=4000).fit(Z[m], Y[m])
    m2 = np.isin(Y, CLASSES + BAD + ["driving"])
    bad = LogisticRegression(C=0.03, max_iter=4000, class_weight="balanced").fit(Z[m2], np.isin(Y[m2], BAD))
    MODEL.write_text(json.dumps(dict(
        mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), classes=ang.classes_.tolist(),
        ang_coef=ang.coef_.tolist(), ang_bias=ang.intercept_.tolist(),
        bad_coef=bad.coef_[0].tolist(), bad_bias=float(bad.intercept_[0]))))
    print(f"  learned from {len(Y)} frames -> {MODEL.name}")
    train_taste(labels)


# ---------------------------------------------------------------- your taste
# Judges' rules are a start, but what counts as a GOOD drift for your videos is
# learned from the drifts you said you liked ("good") or didn't ("bad").
FEATS = ["length", "time sideways", "share sideways", "share just driving", "share over-rotated",
         "wobble", "linked corners", "speed", "slowest speed", "share stalled",
         "crash risk", "crash right after", "no car", "camera swing", "direction flips"]


def segments(d):
    """Cut the stream into drift clips: each slide (or chain of linked slides) with a
    short lead-in and exit, cut before any crash. Returns [(start, end)], features."""
    t = d["t"]
    ang, nocar, bad = car_state(d["emb"])
    a, s, b, yaw = smooth(ang, 3), smooth(d["spd"], 5), smooth(bad, 3), smooth(d["yaw"], 5)
    ref = np.percentile(s[nocar < 0.5], 75) + 1e-3
    on = (a > 0.9) & (nocar < 0.4)
    runs, i, gap = [], 0, int(1.5 * FPS)       # slides less than 1.5s apart are one linked run
    while i < len(t):
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and on[j + 1:j + 1 + gap].any():
            j += 1 + int(np.argmax(on[j + 1:j + 1 + gap]))
        runs.append((i, j))
        i = j + 1
    clips, F = [], []
    for i, j in runs:
        lo, hi = max(0, i - 3), min(len(t) - 1, j + 2)       # ~0.75s entry, 0.5s exit
        hit = np.flatnonzero(b[lo:min(len(t), hi + 6)] > 0.7)    # crash in the clip or just after
        if len(hit):
            hi = min(hi, lo + int(hit[0]) - 2)                  # stop half a second before it
        if (hi - lo) / FPS < 1.5 or (a[lo:hi + 1] > 0.9).sum() / FPS < 1.0:
            continue
        aa, ss, yy = a[lo:hi + 1], s[lo:hi + 1] / ref, yaw[lo:hi + 1]
        dr = aa > 0.9
        ys = np.sign(yy[np.abs(yy) > 0.6])
        F.append([(hi - lo) / FPS, (aa > 1.3).sum() / FPS, (aa > 1.3).mean(), (aa < 0.6).mean(),
                  (aa > 1.85).mean(), np.abs(np.diff(aa)).mean() * FPS, int((dr[1:] & ~dr[:-1]).sum()) + 1,
                  np.median(ss), np.percentile(ss, 10), (ss < 0.3).mean(),
                  np.sort(b[lo:hi + 1])[-2:].mean(), b[hi + 1:hi + 9].max() if hi + 1 < len(t) else 0,
                  nocar[lo:hi + 1].mean(), np.abs(yy).mean(),
                  int((np.diff(ys) != 0).sum()) if len(ys) > 1 else 0])
        clips.append((float(t[lo]), float(t[hi])))
    return clips, np.array(F).reshape(-1, len(FEATS))


def _overlap(clip, spans):
    a, b = clip
    return max([max(0, min(b, y) - max(a, x)) for x, y in spans] or [0]) / max(b - a, 1e-3)


def train_taste(labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X, y, w = [], [], []
    for vid, info in labels.items():
        if vid.startswith("_") or not (info.get("good") or info.get("ok")):
            continue
        cached = CACHE / f"{vid}_drift.npz"
        if not cached.exists():
            print(f"  {vid}: analyse the stream first to learn your taste from it")
            continue
        clips, F = segments(dict(np.load(cached)))
        sp = {k: [(parse_t(a), parse_t(b)) for a, b in info.get(k, [])] for k in ("good", "ok", "bad")}
        n = {"good": 0, "ok": 0, "bad": 0, "other": 0}
        for c, f in zip(clips, F):
            if _overlap(c, sp["good"]) > 0.5:
                k, yy, ww = "good", 1, 3.0
            elif _overlap(c, sp["bad"]) > 0.3:
                k, yy, ww = "bad", 0, 3.0
            elif _overlap(c, sp["ok"]) > 0.5:
                k, yy, ww = "ok", 1, 1.0            # good, not the best
            else:
                k, yy, ww = "other", 0, 0.3         # not rated: counts a little against
            n[k] += 1
            X.append(f); y.append(yy); w.append(ww)
        print(f"  {vid}: drift clips matched  " + ", ".join(f"{k} {v}" for k, v in n.items()))
    if not X or 1 not in y:
        return
    X, y, w = np.array(X), np.array(y), np.array(w)
    w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()             # balance the two sides
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.3, max_iter=4000).fit(sc.transform(X), y, sample_weight=w)
    TASTE.write_text(json.dumps(dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                                     coef=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]),
                                     rated=int((y == 1).sum()))))
    top = sorted(zip(clf.coef_[0], FEATS), key=lambda x: -abs(x[0]))[:6]
    print("  your taste: " + ", ".join(f"{'more' if c > 0 else 'less'} {n}" for c, n in top))
    print(f"  -> {TASTE.name}")


def taste_score(F):
    """0..1 per drift clip. What you've said so far: long, fully sideways slides,
    mostly drifting rather than plain driving, smooth, and nowhere near a crash.
    Once you've rated enough drifts (12+ good/ok), the model learned from your
    ratings is blended in."""
    f = {n: F[:, i] for i, n in enumerate(FEATS)}
    rule = (np.minimum(f["time sideways"], 6) / 6 * 2 + f["share sideways"] * 2
            - f["share just driving"] * 3 - f["wobble"] * 1
            - f["crash risk"] * 3 - f["crash right after"] * 1.5)
    rule = 1 / (1 + np.exp(-(rule - 1.5) * 2))
    if TASTE.exists():
        T = json.loads(TASTE.read_text())
        if T.get("rated", 0) >= 12:
            z = (F - np.array(T["mean"])) / np.array(T["scale"])
            return 0.5 * rule + 0.5 / (1 + np.exp(-(z @ np.array(T["coef"]) + T["bias"])))
    return rule


def taste_rank(d, t_from=0, t_to=1e9, never=()):
    clips, F = segments(d)
    if not clips:
        return []
    p = taste_score(F)
    picks = []
    for i in np.argsort(-p):
        (lo, hi), f = clips[i], dict(zip(FEATS, F[i]))
        if lo < t_from or hi > t_to or any(lo < b and hi > a for a, b in never):
            continue
        if f["no car"] > 0.15 or f["crash risk"] > 0.6:
            continue
        picks.append(dict(start=lo, end=hi, score=round(float(p[i]) * 10, 1),
                          sideways=round(f["time sideways"], 1), wobble=round(f["wobble"], 2),
                          corners=int(f["linked corners"]), crash=round(f["crash risk"], 2), rejected=[]))
    return picks


def review(url, picks, path):
    """A numbered reel of drifts for you to rate ("3 and 5 are good, 2 is bad")."""
    import tempfile
    src, _ = stream_url(url, "1080")
    tmp = Path(tempfile.mkdtemp())
    parts = []
    for k, p in enumerate(picks, 1):
        out = tmp / f"{k}.mp4"
        txt = f"{k}   {fmt(p['start'])[2:].replace(':', '.')}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *_proxy_args(), "-ss", str(p["start"]), "-i", src,
                        "-t", str(p["end"] - p["start"]), "-vf",
                        f"scale=1280:720,drawtext=text='{txt}':x=30:y=30:fontsize=72:fontcolor=yellow:"
                        "borderw=5,format=yuv420p", "-r", "30", "-c:v", "libx264", "-crf", "23",
                        "-preset", "veryfast", "-c:a", "aac", "-ar", "48000", str(out)], check=True)
        parts.append(out)
    (tmp / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"),
                    "-c", "copy", str(path)], check=True)
    return path


def car_state(emb):
    """Per frame: expected angle (0..2), P(no car), P(crash/spin)."""
    M = json.loads(MODEL.read_text())
    z = (emb.astype(np.float32) - np.array(M["mean"])) / np.array(M["scale"])
    lg = z @ np.array(M["ang_coef"]).T + np.array(M["ang_bias"])
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    cl = M["classes"]
    nocar = p[:, cl.index("x")]
    car = 1 - nocar + 1e-6
    angle = sum(p[:, cl.index(k)] * int(k) for k in "012") / car
    bad = 1 / (1 + np.exp(-(z @ np.array(M["bad_coef"]) + M["bad_bias"])))
    return angle, nocar, bad


# ---------------------------------------------------------------- judging
def smooth(x, k):
    return np.convolve(x, np.ones(k) / k, "same")


def judge(d, t_from=0, t_to=1e9, never=()):
    t = d["t"]
    angle, nocar, bad = car_state(d["emb"])
    ang = smooth(angle, 5)                       # ~1s
    spd = smooth(d["spd"], 5)
    yaw = smooth(d["yaw"], 5)
    bad_s = smooth(bad, 3)
    on = (ang > 0.95) & (nocar < 0.5) & (t >= t_from) & (t <= t_to)
    # merge runs separated by short dips (< 0.75s)
    runs, i = [], 0
    while i < len(t):
        if on[i]:
            j = i
            while j + 1 < len(t) and (on[j + 1] or on[j + 1:j + 4].any()):
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    ref_speed = np.percentile(spd[nocar < 0.5], 75) + 1e-3
    out = []
    for i, j in runs:
        dur = t[j] - t[i]
        if dur < 1.2:
            continue
        seg = slice(i, j + 1)
        a = ang[seg]
        held = (a > 1.25).sum() / FPS                          # time properly sideways
        peak = np.sort(a)[-max(1, len(a) // 2):].mean()        # typical angle at full slide
        speed = np.clip(np.median(spd[seg]) / ref_speed, 0, 1.2)
        # bobbles: angle collapses and grabs back while still in the slide
        da = np.diff(a)
        bobbles = int(((da[:-1] < -0.08) & (da[1:] > 0.08)).sum())
        fluid = np.clip(1 - 0.25 * bobbles - np.std(np.diff(a)) * 4, 0, 1)
        # transition: the camera swings one way then the other while sideways
        ys = np.sign(yaw[seg][np.abs(yaw[seg]) > 0.6])
        flips = int((np.diff(ys) != 0).sum()) if len(ys) > 1 else 0
        lo, hi = t[i] - 1.5, t[j] + 1.2                        # show the entry and the exit
        near = (t >= lo) & (t <= hi + 2.0)
        crash = float(np.sort(bad_s[near])[-3:].mean())        # sure for ~1s, not one odd frame
        reasons = []
        if crash > 0.9:
            reasons.append("crash/spin")
        if nocar[near].mean() > 0.15 or nocar[near].max() > 0.6:
            reasons.append("menu/on foot")
        if any(lo < b and hi > a2 for a2, b in never):
            reasons.append("never-use")
        score = (0.40 * np.clip((peak - 0.9) / 0.9, 0, 1)       # angle
                 + 0.25 * np.clip(held / 3.0, 0, 1)             # commitment
                 + 0.15 * speed                                 # speed
                 + 0.10 * fluid                                 # fluidity
                 + 0.10 * min(flips, 2) / 2)                    # transitions
        out.append(dict(start=float(lo), end=float(hi), score=round(float(score) * 10, 1),
                        angle=round(float(peak), 2), held=round(float(held), 1),
                        speed=round(float(speed), 2), fluid=round(float(fluid), 2),
                        transitions=flips, crash=round(crash, 2), rejected=reasons))
    out.sort(key=lambda p: -p["score"])
    return out


# ---------------------------------------------------------------- output
def sheet(url, picks, path):
    src, _ = stream_url(url, "480")
    rows = []
    for k, p in enumerate(picks):
        img = CACHE / f"_drow{k}.jpg"
        n = 8
        step = max((p["end"] - p["start"]) / n, 0.25)
        label = f"{k + 1}  {fmt(p['start']).replace(':', '.')}  score {p['score']}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *_proxy_args(), "-ss", str(p["start"]),
                        "-i", src, "-t", str(step * n), "-vf",
                        f"fps={1 / step},scale=240:-2,drawtext=text='{label}':x=4:y=4:"
                        f"fontsize=15:fontcolor=yellow:borderw=2,tile={n}x1",
                        "-frames:v", "1", str(img)], check=False)
        rows.append(img)
    rows = [r for r in rows if r.exists()]
    if rows:
        ins = sum([["-i", str(r)] for r in rows], [])
        subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex",
                        f"vstack=inputs={len(rows)}" if len(rows) > 1 else "null", str(path)])
        for r in rows:
            r.unlink()
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--from", dest="t_from", default="0")
    ap.add_argument("--to", dest="t_to", default=None)
    ap.add_argument("--all", action="store_true", help="also list rejected drifts and why")
    ap.add_argument("--sheet", action="store_true", help="contact sheet of the picks")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--review", type=int, metavar="N",
                    help="make a numbered reel of N drifts you haven't rated yet, to rate")
    ap.add_argument("--rules", action="store_true", help="ignore your taste, use judges' rules only")
    a = ap.parse_args()
    if a.train:
        return train()
    if not a.url:
        ap.error("give a stream URL, or --train")
    vid = a.url.rstrip("/").split("/")[-1]
    d = analyse(a.url, vid)
    info = json.loads(LABELS.read_text()).get(vid, {}) if LABELS.exists() else {}
    span = lambda key: [(parse_t(x), parse_t(y)) for x, y in info.get(key, [])]
    t_from, t_to = parse_t(a.t_from), parse_t(a.t_to) if a.t_to else 1e9
    taste = not a.rules
    if a.review:
        picks = taste_rank(d, t_from, t_to, span("never") + span("good") + span("ok") + span("bad"))[:a.review]
        path = review(a.url, picks, CACHE / f"{vid}_review.mp4")
        print("\n  rate these: tell me which numbers are good or bad")
        for k, p in enumerate(picks, 1):
            print(f"  {k:<2} {fmt(p['start'])}-{fmt(p['end'])}")
        print(f"  review reel: {path}")
        return
    if taste:
        allp = taste_rank(d, t_from, t_to, span("never") + span("bad"))
    else:
        allp = judge(d, t_from, t_to, span("never") + span("bad"))
    picks = [p for p in allp if not p["rejected"]][:a.top]
    if a.json:
        print(json.dumps(allp if a.all else picks, indent=1))
        return
    if taste:
        print(f"\n  #  {'when':16} score  sideways  wobble  corners  (ranked by your taste)")
        for k, p in enumerate(picks, 1):
            print(f"  {k:<2} {fmt(p['start'])}-{fmt(p['end'])[2:]}  {p['score']:>4}   {p['sideways']:>4}s"
                  f"    {p['wobble']:.2f}    {p['corners']}")
    else:
        print(f"\n  #  {'when':16} score  angle held  speed fluid trans")
        for k, p in enumerate(picks, 1):
            print(f"  {k:<2} {fmt(p['start'])}-{fmt(p['end'])[2:]}  {p['score']:>4}   {p['angle']:.2f} "
                  f"{p['held']:>4}s  {p['speed']:.2f}  {p['fluid']:.2f}  {p['transitions']}")
        if a.all:
            print("\n  rejected:")
            for p in allp:
                if p["rejected"]:
                    print(f"     {fmt(p['start'])}-{fmt(p['end'])[2:]}  {p['score']:>4}  {', '.join(p['rejected'])}")
    print("\n  --at " + ",".join(f"{fmt(p['start'])}-{fmt(p['end'])}" for p in picks))
    if a.sheet:
        print(f"  contact sheet: {sheet(a.url, picks, CACHE / f'{vid}_drifts.jpg')}")

if __name__ == "__main__":
    main()
