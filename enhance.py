"""AI upscale of the gameplay window (Real-ESRGAN general x4v3, runs on CPU).

Slow without a graphics card (~3-4 s per frame), so use it only on the
shorts you plan to post:  --ai-enhance
The model (~5 MB) is downloaded from Hugging Face into models/ on first use.
"""
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "realesr-general-x4v3.onnx"
MODEL_URL = ("https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/"
             "resolve/main/onnx/model.onnx")
OUT_W, OUT_H = 1080, 1350        # the grumpy-style gameplay window


def _session():
    import onnxruntime as ort
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        print("  downloading the AI upscaler model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    o = ort.SessionOptions()
    return ort.InferenceSession(str(MODEL), o, providers=["CPUExecutionProvider"])


def enhance_window(src, start, length, out, mix=0.7, fast=True, fps=30):
    """Write `out`: the 4:5 center of src[start:start+length], AI-upscaled to
    1080x1350. mix = how much AI vs. plain resize (keeps some real texture);
    fast = run the model on a half-size frame (about 3.5x quicker)."""
    import numpy as np
    from PIL import Image
    sess = _session()
    cw, ch = 864, 1080                       # 4:5 crop of a 1080p frame
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(src),
         "-vf", f"fps={fps},scale=-2:1080,crop={cw}:{ch}", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE)
    total = int(length * fps)
    n, t0, size = 0, time.time(), cw * ch * 3
    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        im = Image.frombytes("RGB", (cw, ch), buf)
        small = im.resize((cw // 2, ch // 2), Image.LANCZOS) if fast else im
        x = np.asarray(small, np.float32).transpose(2, 0, 1)[None] / 255
        y = sess.run(None, {"input": x})[0][0]
        ai = Image.fromarray((np.clip(y, 0, 1) * 255).round().astype("uint8").transpose(1, 2, 0))
        ai = ai.resize((OUT_W, OUT_H), Image.LANCZOS)
        plain = im.resize((OUT_W, OUT_H), Image.LANCZOS)
        enc.stdin.write(Image.blend(plain, ai, mix).tobytes())
        n += 1
        if n % 30 == 0:
            el = time.time() - t0
            print(f"    AI upscale: {n}/{total} frames, ~{(total - n) * el / n / 60:.0f} min left",
                  flush=True)
    enc.stdin.close()
    enc.wait()
    dec.wait()
    return out
