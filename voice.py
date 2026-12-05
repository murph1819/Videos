"""Captions from your voice (speech-to-text with faster-whisper).

Words are grouped into short punchy chunks (TikTok style), low-confidence
guesses are dropped, and swear words are softened (f*ck) by default.
The first run downloads the speech model from Hugging Face (~1.5 GB).
"""
import re
import subprocess

_model = None
CENSOR = {"fuck": "f*ck", "fucking": "f*cking", "shit": "sh*t", "bitch": "b*tch",
          "nigga": "n*gga", "damn": "damn", "ass": "a**"}


def _get_model(name="medium.en"):
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(name, device="cpu", compute_type="int8")
    return _model


def _pcm(path):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1",
                          "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def words(path, skip=0.0, length=None,
          prompt="GTA 6 stream commentary, money glitch, stash bag, crouch, 100k"):
    """[(word, start, end, prob)] with times relative to `skip` seconds in."""
    segs, _ = _get_model().transcribe(_pcm(path), word_timestamps=True,
                                      vad_filter=False, initial_prompt=prompt)
    out = []
    for s in segs:
        for w in s.words:
            a, b = w.start - skip, w.end - skip
            if b <= 0 or (length is not None and a >= length):
                continue
            out.append((w.word.strip(), max(0.0, a), b, w.probability))
    return out


def chunks(ws, max_words=5, min_prob=0.5, censor=True, fixes=None, max_show=2.0):
    """Group words into caption chunks: [(text, start, end)].
    Breaks at punctuation, pauses and every `max_words` words; chunks the
    model was unsure about (average confidence < min_prob) are dropped."""
    ws = [w for w in ws if w[3] >= 0.1]          # drop near-random single words
    groups, cur = [], []
    for w in ws:
        if cur and (len(cur) >= max_words or w[1] - cur[-1][2] > 0.8):
            groups.append(cur); cur = []
        cur.append(w)
        if re.search(r"[.,!?]$", w[0]):
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        if sum(w[3] for w in g) / len(g) < min_prob:   # the model was guessing
            continue
        text = " ".join(w[0] for w in g).strip(" .,")
        for old, new in (fixes or {}).items():
            text = re.sub(rf"\b{re.escape(old)}\b", new, text, flags=re.I)
        if censor:
            text = re.sub(r"[A-Za-z]+", lambda m: CENSOR.get(m.group(0).lower(), m.group(0)), text)
        if text:
            start = g[0][1]
            end = min(g[-1][2] + 0.25, max(g[-1][1] + 0.6, start + 0.5), start + max_show)
            out.append([text.lower(), start, end])
    for i in range(len(out) - 1):                # no overlaps
        out[i][2] = min(out[i][2], out[i + 1][1])
    return [tuple(c) for c in out]
