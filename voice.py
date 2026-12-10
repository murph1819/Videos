"""Captions from your voice (speech-to-text with faster-whisper).

Words are grouped into short punchy chunks (TikTok style), low-confidence
guesses are dropped, and swear words are softened (f*ck) by default.
The first run downloads the speech model from Hugging Face (~1.5 GB).
"""
import re
import subprocess

_model = None
# phrases speech-to-text invents on quiet audio (YouTube outro habits)
HALLUCINATIONS = re.compile(
    r"(thanks?( you)?( so much)? )?for watching[.!]*|"
    r"(please )?(don't forget to )?((like|share|comment)[,!]? )*(and )?subscribe[.!]*|"
    r"(please )?don't forget to[^.!?]*|see you (guys )?(in the )?next (one|video|time)[.!]*",
    re.I)
CENSOR = {"fuck": "f*ck", "fucking": "f*cking", "shit": "sh*t", "bitch": "b*tch",
          "nigga": "n*gga", "damn": "damn", "ass": "a**"}


_SOFTEN = re.compile(r"(fuck|shit|bitch|retard)", re.I)


def censor_text(text):
    """Soften swear words, also inside longer words (bullshit -> bullsh*t)."""
    text = re.sub(r"[A-Za-z]+", lambda m: CENSOR.get(m.group(0).lower(), m.group(0)), text)
    soft = {"fuck": (1, 2), "shit": (2, 3), "bitch": (1, 2), "retard": (1, 2)}   # which letter to star
    def star(m):
        w = m.group(0)
        a, b = soft[w.lower()]
        return w[:a] + "*" + w[b:]
    return _SOFTEN.sub(star, text)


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
            text = censor_text(text)
        if text:
            start = g[0][1]
            end = min(g[-1][2] + 0.25, max(g[-1][1] + 0.6, start + 0.5), start + max_show)
            out.append([text.lower(), start, end])
    for i in range(len(out) - 1):                # no overlaps
        out[i][2] = min(out[i][2], out[i + 1][1])
    return [tuple(c) for c in out]


def drop_hallucinations(ws):
    """Remove words that belong to made-up outro phrases ("thanks for watching")."""
    text, spans, pos = "", [], 0
    for w in ws:
        spans.append((pos, pos + len(w[0])))
        text += w[0] + " "
        pos += len(w[0]) + 1
    bad = [m.span() for m in HALLUCINATIONS.finditer(text)]
    return [w for w, (a, b) in zip(ws, spans)
            if not any(a < e and b > s_ for s_, e in bad)]


def karaoke(ws, max_words=3, min_prob=0.5, censor=True, fixes=None, gap=0.6):
    """Word-by-word captions: [(chunk_words, highlighted_index, start, end)].
    Words are grouped in short chunks (max 3); each word is highlighted
    while it is being said."""
    ws = drop_hallucinations([w for w in ws if w[3] >= 0.1])
    groups, cur = [], []
    for w in ws:
        if cur and (len(cur) >= max_words or w[1] - cur[-1][2] > gap):
            groups.append(cur); cur = []
        cur.append(w)
        if re.search(r"[.,!?]$", w[0]):
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        if sum(w[3] for w in g) / len(g) < min_prob:
            continue
        text = " ".join(w[0] for w in g)
        for old, new in (fixes or {}).items():
            text = re.sub(rf"\b{re.escape(old)}\b", new, text, flags=re.I)
        if censor:
            text = censor_text(text)
        words = [re.sub(r"^[^\w*']+|[^\w*'?!]+$", "", x) for x in text.split()]
        words = [re.sub(r"([?!])[?!]{2,}", lambda m: m.group(0)[:2], x) for x in words if x]
        if not words:
            continue
        if len(words) == len(g):
            starts = [w[1] for w in g]
            last_end = g[-1][2]
        else:                       # a fix changed the word count: spread evenly
            a, b = g[0][1], g[-1][2]
            starts = [a + (b - a) * i / len(words) for i in range(len(words))]
            last_end = b
        for i in range(len(words)):
            s = starts[i]
            e = starts[i + 1] if i + 1 < len(words) else min(last_end + 0.35, s + 1.2)
            out.append([words, i, s, max(e, s + 0.12)])
    for i in range(len(out) - 1):
        out[i][3] = min(out[i][3], out[i + 1][2])
    return [tuple(x) for x in out]
