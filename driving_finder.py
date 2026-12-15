#!/usr/bin/env python3
"""Find the best driving moments (drifts, jumps, hairpin turns, clean rally runs)
in a Twitch broadcast, and skip crashes, menus, on-foot scenes and nudity.

How it decides, every quarter second of the stream:
  * vision  - CLIP turns each frame into an embedding and compares it with
              descriptions like "rally car drifting sideways kicking up dust"
  * motion  - optical flow measures how hard the camera swings through a turn,
              how fast the ground is moving, and violent jolts or sudden stops
  * audio   - sharp loud onsets (impact thumps)
  * learned - two small classifiers trained on hand-checked moments from past
              streams (driving_labels.json): "is this a highlight?" and
              "is this a crash?". Add labels and run --train to teach it more.
Good moments are grown into short windows; anything with a crash, menu, on-foot
scene or nudity nearby is thrown out, and the rest are ranked.

Usage:
  python3 driving_finder.py https://www.twitch.tv/videos/123456
  python3 driving_finder.py https://www.twitch.tv/videos/123456 --top 15 --sheet
  python3 driving_finder.py https://www.twitch.tv/videos/123456 --kind drift
  python3 driving_finder.py https://www.twitch.tv/videos/123456 --compile 60 --title "BEST DRIFTS"
  python3 driving_finder.py https://www.twitch.tv/videos/123456 --from 15:00 --to 40:00
  python3 driving_finder.py --train          # re-learn from driving_labels.json

The first run analyses the stream at low resolution (about 1 minute per 5
minutes of video) and caches it in Clips/analysis/, so later runs are instant.
--compile hands the picks to twitch_clips.py, which renders the short as usual.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "Clips" / "analysis"
LABELS = ROOT / "driving_labels.json"
HEAD = ROOT / "driving_head.json"
FPS = 4            # motion is measured at 4 frames/s
CLIP_EVERY = 2     # vision runs on every 2nd frame (2 frames/s)
W, H = 320, 180
SR = 8000

# Each category is a few descriptions; CLIP scores the frame against all of them.
PROMPTS = {
    "drift": ["a rally car drifting sideways around a corner on a dirt road",
              "a car sliding sideways with a big cloud of dust behind it",
              "a car powersliding through a gravel hairpin"],
    "jump": ["a car flying through the air off a jump",
             "a rally car airborne above a dirt road",
             "a car in mid-air with its wheels off the ground"],
    "rally": ["a rally car speeding along a winding gravel mountain road",
              "a car racing down a dirt road through a forest",
              "a blue rally car driving fast on a dusty trail"],
    "straight": ["a car driving straight down a highway",
                 "a car cruising slowly on a paved city street"],
    "crash": ["a car crashed into a tree",
              "a car flipped upside down",
              "a car rolling over on its roof",
              "a wrecked car lying on its side",
              "a car smashing into another car",
              "a car stuck in bushes after going off the road",
              "a car crashing into a wall"],
    "menu": ["a video game map screen", "a phone screen with app icons",
             "a pause menu with text", "a black loading screen", "a blurry menu overlay"],
    "foot": ["a person walking on the road", "a person standing next to a car",
             "a woman standing at a gas station"],
    "nude": ["a naked person", "a nude woman", "a person in underwear"],
}
CATS = list(PROMPTS)


# ---------------------------------------------------------------- stream access
def stream_url(url, quality="360"):
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True,
            "format": f"best[height<={quality}]/worst"}
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=False)
    return info["url"], info.get("duration") or 0


def _proxy_args():
    p = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not p:
        return []
    a = ["-http_proxy", p]
    ca = os.environ.get("SSL_CERT_FILE") or "/root/.ccr/ca-bundle.crt"
    if os.path.exists(ca):
        a += ["-ca_file", ca]
    return a


def read_frames(src, t0, t1):
    cmd = ["ffmpeg", "-v", "error", *_proxy_args(), "-ss", str(t0), "-i", src,
           "-t", str(t1 - t0), "-an",
           "-vf", f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.wait()


def read_audio(src, t0, t1):
    cmd = ["ffmpeg", "-v", "error", *_proxy_args(), "-ss", str(t0), "-i", src,
           "-t", str(t1 - t0), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


# ---------------------------------------------------------------- features
def _emb(o):
    # newer transformers wrap the projected embedding in an output object
    return o if hasattr(o, "norm") else o.pooler_output


class Vision:
    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        torch.set_num_threads(os.cpu_count() or 4)
        name = "openai/clip-vit-base-patch32"
        print("  loading vision model (first time downloads ~600MB)")
        self.torch = torch
        self.model = CLIPModel.from_pretrained(name).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        texts = [t for c in CATS for t in PROMPTS[c]]
        with torch.no_grad():
            ti = self.proc(text=texts, return_tensors="pt", padding=True)
            te = _emb(self.model.get_text_features(**ti))
        self.text = (te / te.norm(dim=-1, keepdim=True)).numpy()

    def embed(self, frames):
        with self.torch.no_grad():
            ii = self.proc(images=list(frames), return_tensors="pt")
            ie = _emb(self.model.get_image_features(**ii))
            ie = ie / ie.norm(dim=-1, keepdim=True)
        return ie.numpy().astype(np.float32)


_TEXT = None


def zero_shot(emb):
    """Category probabilities from image embeddings (CLIP zero-shot)."""
    global _TEXT
    if _TEXT is None:
        _TEXT = Vision().text
    owner = np.array([CATS.index(c) for c in CATS for _ in PROMPTS[c]])
    logits = 100 * emb @ _TEXT.T
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return np.stack([p[:, owner == k].sum(1) for k in range(len(CATS))], 1)


def motion(prev, cur):
    """(camera yaw rate, ground speed, jolt) between two small gray frames."""
    import cv2
    f = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    top = f[: f.shape[0] // 2]          # background: sky, trees, road ahead
    yaw = float(np.median(top[..., 0]))  # whole-scene sideways swing = turning
    mag = np.linalg.norm(f, axis=-1)
    spread = float(np.percentile(mag, 90) - np.percentile(mag, 10))
    return yaw, float(np.median(mag)), spread


def cache_path(vid, t0, t1):
    return CACHE / (f"{vid}.npz" if not t0 and not t1 else f"{vid}_{int(t0)}_{int(t1)}.npz")


def analyse(url, vid, t0=0, t1=None, chunk=300):
    CACHE.mkdir(parents=True, exist_ok=True)
    out = cache_path(vid, t0, t1)
    if out.exists():
        return dict(np.load(out))
    import cv2
    src, dur = stream_url(url)
    end = t1 or dur
    print(f"> analysing {fmt(t0)}-{fmt(end)} of stream {vid}")
    vis = Vision()
    emb, yaw, mag, spread, times = [], [], [], [], []
    for a in range(int(t0), int(end), chunk):
        b = min(a + chunk, end)
        frames = list(read_frames(src, a, b))
        gray = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_RGB2GRAY) for f in frames]
        for i in range(len(frames)):
            y, m, s = motion(gray[i - 1], gray[i]) if i else (0.0, 0.0, 0.0)
            yaw.append(y); mag.append(m); spread.append(s)
            times.append(a + i / FPS)
        sel = frames[::CLIP_EVERY]
        for j in range(0, len(sel), 32):
            for row in vis.embed(sel[j:j + 32]):
                emb.extend([row] * CLIP_EVERY)
        emb = emb[:len(times)]
        print(f"  {fmt(b)} / {fmt(end)}", flush=True)
    audio = read_audio(src, t0, end)
    times = np.array(times)
    d = dict(t=times, emb=np.array(emb, np.float16), yaw=np.array(yaw),
             mag=np.array(mag), spread=np.array(spread),
             onset=onsets(audio, times - t0), t0=t0, t1=end)
    np.savez_compressed(out, **d)
    return d


def onsets(audio, times):
    """How sharply the sound jumps above its recent level at each frame time."""
    win = SR // 20  # 50ms
    n = len(audio) // win
    rms = np.sqrt((audio[: n * win].reshape(n, win) ** 2).mean(1)) + 1e-4
    db = 20 * np.log10(rms)
    base = np.array([np.median(db[max(0, i - 20):i]) if i else db[0] for i in range(n)])
    jump = np.clip(db - base, 0, None)
    idx = np.clip((times * 20).astype(int), 0, n - 1)
    return np.array([jump[max(0, i - 2):i + 3].max() for i in idx])


# ---------------------------------------------------------------- per-frame features
def smooth(x, k):
    return np.convolve(x, np.ones(k) / k, "same")


def shift(x, k):
    """x moved k frames earlier (value at t is x[t+k]); edges repeat."""
    idx = np.clip(np.arange(len(x)) + k, 0, len(x) - 1)
    return x[idx]


def features(d):
    """Embedding + zero-shot scores + motion/audio context, one row per frame."""
    emb = d["emb"].astype(np.float32)
    zs = zero_shot(emb)
    yaw = smooth(np.abs(d["yaw"]), 3)
    mag = smooth(d["mag"], 3)
    spread = d["spread"]
    jolt = np.clip(spread - smooth(spread, 9), 0, None)
    onset = d["onset"]
    ctx = []
    for x in (yaw, mag, jolt, onset):
        ctx += [x, shift(x, -4), shift(x, 4), shift(x, 8)]        # now, 1s before, 1s and 2s after
    stop = mag - np.minimum(shift(mag, 4), shift(mag, 8))          # sudden loss of speed
    ctx += [stop, smooth(onset, 9), smooth(jolt, 9)]
    zctx = np.concatenate([zs, shift(zs, 4), shift(zs, 8), shift(zs, -4)], 1)  # what happens next
    return np.concatenate([emb, zctx, np.stack(ctx, 1)], 1), zs


# ---------------------------------------------------------------- learning
def labelled_frames(d, spans):
    t = d["t"]
    y = np.full(len(t), -1)
    for name, val in (("clean", 0), ("highlight", 1), ("crash", 2), ("skip", 3)):
        for a, b in spans.get(name, []):
            y[(t >= parse_t(a)) & (t <= parse_t(b))] = val
    return y


def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    labels = json.loads(LABELS.read_text())
    sets = []
    for vid, info in labels.items():
        if vid.startswith("_"):
            continue
        rng = info.get("analyse")
        t0, t1 = (parse_t(rng[0]), parse_t(rng[1])) if rng else (0, None)
        d = analyse(f"https://www.twitch.tv/videos/{vid}", vid, t0, t1)
        X, _ = features(d)
        y = labelled_frames(d, info)
        keep = y >= 0
        sets.append((vid, X[keep], y[keep]))
        print(f"  {vid}: " + ", ".join(f"{n} {int((y == v).sum() / FPS)}s" for n, v in
                                       (("clean", 0), ("highlight", 1), ("crash", 2), ("skip", 3))))

    def fit(X, y, pos, neg):
        m = np.isin(y, pos + neg)
        sc = StandardScaler().fit(X[m])
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000)
        clf.fit(sc.transform(X[m]), np.isin(y[m], pos))
        return sc, clf

    heads = {"crash": ([2], [0, 1, 3]), "highlight": ([1], [0])}
    # honest check: train on the other streams, test on each held-out stream
    if len(sets) > 1:
        print("\n  held-out test (trained without that stream):")
        for k, (vid, Xt, yt) in enumerate(sets):
            Xtr = np.concatenate([s[1] for j, s in enumerate(sets) if j != k])
            ytr = np.concatenate([s[2] for j, s in enumerate(sets) if j != k])
            line = f"    {vid}:"
            for name, (pos, neg) in heads.items():
                m = np.isin(yt, pos + neg)
                if not m.any() or not np.isin(yt, pos).any() or not np.isin(ytr, pos).any():
                    continue
                sc, clf = fit(Xtr, ytr, pos, neg)
                p = clf.predict_proba(sc.transform(Xt[m]))[:, 1]
                truth = np.isin(yt[m], pos)
                caught = (p[truth] > 0.5).mean()
                false = (p[~truth] > 0.5).mean()
                line += f"  {name}: catches {caught:.0%}, false alarms {false:.0%}"
            print(line)
    X = np.concatenate([s[1] for s in sets])
    y = np.concatenate([s[2] for s in sets])
    out = {}
    for name, (pos, neg) in heads.items():
        sc, clf = fit(X, y, pos, neg)
        out[name] = dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                         coef=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]))
    HEAD.write_text(json.dumps(out))
    print(f"  saved {HEAD.name}")


def apply_head(X, h):
    z = (X - np.array(h["mean"])) / np.array(h["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(h["coef"]) + h["bias"])))


# ---------------------------------------------------------------- scoring
def score(d):
    X, zs = features(d)
    P = {c: zs[:, i] for i, c in enumerate(CATS)}
    turn = np.clip(smooth(np.abs(d["yaw"]), 3) / 6.0, 0, 1)   # 6 px/frame swing = full turn
    bad = P["menu"] + P["foot"]
    if HEAD.exists():
        heads = json.loads(HEAD.read_text())
        good = apply_head(X, heads["highlight"]) * (1 - bad)
        crash = apply_head(X, heads["crash"])
    else:  # untrained fallback: zero-shot + motion rules
        jolt = np.clip((d["spread"] - smooth(d["spread"], 9)) / 8.0, 0, 1)
        thump = np.clip((d["onset"] - 12) / 12, 0, 1)
        good = (1 - bad - P["nude"]) * (P["drift"] + 1.3 * P["jump"] + 0.45 * P["rally"]
                                        + 0.5 * turn * (P["drift"] + P["rally"]))
        crash = P["crash"] + 0.6 * thump * jolt
    kind = np.where(P["jump"] > np.maximum(P["drift"], 0.2), "jump",
                    np.where(P["drift"] > 0.25, "drift",
                             np.where(turn > 0.5, "turn", "rally")))
    return dict(good=smooth(good, 5), crash=smooth(crash, 3), nude=P["nude"],
                menu=bad, kind=kind, turn=turn)


def pick(d, s, top, min_len, max_len, t_from=0, t_to=1e9, crash_limit=0.65, never=()):
    t = d["t"]
    good, crash = s["good"], s["crash"]
    ok = (t >= t_from) & (t <= t_to)
    thr = max(np.percentile(good[ok], 80), 0.3)
    order = np.argsort(-np.where(ok, good, -1))
    picks = []
    used = np.zeros(len(t), bool)
    for i in order:
        if good[i] < thr or len(picks) >= top * 3:
            break
        if used[i]:
            continue
        a = b = i   # grow the window both ways while the action continues
        while a > 0 and good[a - 1] > thr * 0.75 and (t[i] - t[a - 1]) < max_len / 2:
            a -= 1
        while b < len(t) - 1 and good[b + 1] > thr * 0.75 and (t[b + 1] - t[a]) < max_len:
            b += 1
        while t[b] - t[a] < min_len and b < len(t) - 1:
            b += 1
            if t[b] - t[a] < min_len and a > 0:
                a -= 1
        lo, hi = t[a], t[b]
        near = (t >= lo - 1) & (t <= hi + 2.5)   # a crash just after the cut still counts
        if crash[near].max() > crash_limit or s["nude"][(t >= lo - 3) & (t <= hi + 3)].max() > 0.2 \
                or s["menu"][near].mean() > 0.25 or used[near].any() \
                or any(lo < b2 and hi > a2 for a2, b2 in never):   # clips you said never to use
            used[a:b + 1] = True
            continue
        used[near] = True
        seg = slice(a, b + 1)
        kinds, counts = np.unique(s["kind"][seg], return_counts=True)
        picks.append(dict(start=float(lo), end=float(hi), score=float(good[seg].mean()),
                          crash=float(crash[near].max()), kind=str(kinds[counts.argmax()])))
    picks.sort(key=lambda p: -p["score"])
    return picks[:top]


# ---------------------------------------------------------------- output
def fmt(x):
    x = int(round(x))
    return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}"


def parse_t(s):
    if isinstance(s, (int, float)):
        return float(s)
    sec = 0
    for p in str(s).split(":"):
        sec = sec * 60 + float(p)
    return sec


def sheet(url, picks, path):
    """Contact sheet: one row of frames per pick, for a quick human check."""
    src, _ = stream_url(url, "480")
    rows = []
    for k, p in enumerate(picks):
        img = CACHE / f"_row{k}.jpg"
        n = 8
        step = max((p["end"] - p["start"]) / n, 0.25)
        subprocess.run(["ffmpeg", "-v", "error", "-y", *_proxy_args(), "-ss", str(p["start"]),
                        "-i", src, "-t", str(step * n),
                        "-vf", f"fps={1 / step},scale=240:-2,"
                        f"drawtext=text='{k + 1} {p['kind']} {fmt(p['start']).replace(':', '.')}':"
                        "x=4:y=4:fontsize=16:fontcolor=yellow:borderw=2,tile=" + f"{n}x1",
                        "-frames:v", "1", str(img)], check=False)
        rows.append(img)
    rows = [r for r in rows if r.exists()]
    if rows:
        inputs = sum([["-i", str(r)] for r in rows], [])
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex",
                        f"vstack=inputs={len(rows)}" if len(rows) > 1 else "null",
                        str(path)], check=False)
        for r in rows:
            r.unlink()
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", help="https://www.twitch.tv/videos/<id>")
    ap.add_argument("--train", action="store_true", help="learn from driving_labels.json")
    ap.add_argument("--top", type=int, default=10, help="how many moments to list")
    ap.add_argument("--min-len", type=float, default=4)
    ap.add_argument("--max-len", type=float, default=9)
    ap.add_argument("--from", dest="t_from", default="0")
    ap.add_argument("--to", dest="t_to", default=None)
    ap.add_argument("--kind", choices=["drift", "jump", "turn", "rally"], help="only this kind")
    ap.add_argument("--strict", type=float, default=0.65,
                    help="crash risk allowed near a pick (lower = stricter, default 0.65)")
    ap.add_argument("--sheet", action="store_true", help="save a contact sheet of the picks")
    ap.add_argument("--compile", type=float, metavar="SECONDS",
                    help="render a compilation about this long with twitch_clips.py")
    ap.add_argument("--title", default="BEST DRIFTS, TURNS AND JUMPS")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.train:
        return train()
    if not a.url:
        ap.error("give a stream URL, or --train")
    vid = a.url.rstrip("/").split("/")[-1]
    t_from = parse_t(a.t_from)
    t_to = parse_t(a.t_to) if a.t_to else 1e9
    d = analyse(a.url, vid)
    s = score(d)
    never = [(parse_t(x), parse_t(y)) for x, y in
             json.loads(LABELS.read_text()).get(vid, {}).get("never", [])]
    picks = pick(d, s, a.top * 3 if a.kind else a.top, a.min_len, a.max_len, t_from, t_to, a.strict,
                 never)
    if a.kind:
        picks = [p for p in picks if p["kind"] == a.kind][:a.top]
    if a.json:
        print(json.dumps(picks, indent=1))
    else:
        print(f"\n  #  {'when':17} {'kind':6} score  crash-risk")
        for k, p in enumerate(picks, 1):
            print(f"  {k:<2} {fmt(p['start'])}-{fmt(p['end'])[2:]}  {p['kind']:6} "
                  f"{p['score']:.2f}   {p['crash']:.2f}")
        print("\n  --at " + ",".join(f"{fmt(p['start'])}-{fmt(p['end'])}" for p in picks))
    if a.sheet:
        path = CACHE / f"{vid}_picks.jpg"
        print(f"  contact sheet: {sheet(a.url, picks, path)}")
    if a.compile:
        chosen, total = [], 0
        for p in picks:
            if total >= a.compile:
                break
            chosen.append(p)
            total += p["end"] - p["start"]
        # strongest moment first, a jump (if any) saved for the end
        chosen = [p for p in chosen if p["kind"] != "jump"] + [p for p in chosen if p["kind"] == "jump"]
        at = ",".join(f"{fmt(p['start'])}-{fmt(p['end'])}" for p in chosen)
        print(f"> rendering {len(chosen)} moments ({total:.0f}s)")
        subprocess.run([sys.executable, str(ROOT / "twitch_clips.py"), a.url, "--at", at,
                        "--no-hook", "--title", a.title], check=True)


if __name__ == "__main__":
    main()
