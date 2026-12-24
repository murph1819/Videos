"""'Viral' editing style for gaming shorts.

Based on patterns that recur in popular GTA 6 / gaming shorts:
  1. Hook first: flash the most intense moment in the first ~1.5s,
     then cut back to the build-up (a white impact flash marks the cut).
  2. Optional punch-in zooms on the loudest hits (--punch-in; off by default,
     they read as camera shake).
  3. Meme-style caption in a white box with emoji (e.g. "bro thought 😭💀")
     near the top, readable on a phone.
  4. Punchier color (more saturation/contrast) and sharpening.
  5. A thin progress bar along the bottom so viewers stay to the end.
"""
import array
import subprocess
from pathlib import Path

W, H = 1080, 1920
FPS = 30
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
HEAVY = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"


# ---------- audio analysis ----------

def energy_profile(path, start, length, step=0.25):
    """Loudness of the chosen segment in `step`-second bins."""
    rate = 8000
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{length:.2f}",
         "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True, check=True).stdout
    s = array.array("h")
    s.frombytes(raw[: len(raw) - len(raw) % 2])
    n = int(rate * step)
    return [sum(x * x for x in s[i:i + n:4]) / max(1, len(s[i:i + n:4]))
            for i in range(0, len(s), n)], step


def find_peaks(energy, step, count=4, min_gap=2.5):
    """Times (seconds) of the biggest audio spikes, spaced apart.
    Returns (peaks sorted by time, loudest peak or None)."""
    if not energy:
        return [], None
    med = sorted(energy)[len(energy) // 2] or 1
    order = sorted(range(len(energy)), key=lambda i: energy[i], reverse=True)
    peaks = []
    for i in order:
        if energy[i] < med * 2:      # not really a "hit"
            break
        t = i * step
        if all(abs(t - p) >= min_gap for p in peaks):
            peaks.append(t)
        if len(peaks) == count:
            break
    return sorted(peaks), (peaks[0] if peaks else None)


# ---------- caption image ----------

def _is_emoji(ch):
    if len(ch) != 1:
        return False
    o = ord(ch)
    return o >= 0x1F000 or 0x2600 <= o <= 0x27BF or 0x2B00 <= o <= 0x2BFF


def caption_png(text, out_path, size=66, max_w=940, style="box", font_path=None, fill=None):
    """Caption image with real color emoji.
    style="box":     black bold text on a white rounded box (TikTok style)
    style="outline": big heavy white text with a thick black outline, no box
    font_path / fill override the font file and text color (e.g. "#FFD600")."""
    import os
    from PIL import Image, ImageColor, ImageDraw, ImageFont
    outline = style == "outline"
    if outline:
        size = int(size * 1.35)
    if font_path:
        font = ImageFont.truetype(str(font_path), size)
    else:
        font = ImageFont.truetype(HEAVY if outline and os.path.exists(HEAVY) else BOLD, size)
    color = ImageColor.getrgb(fill) + (255,) if fill else None
    efont = ImageFont.truetype(EMOJI, 109)   # Noto emoji only renders at 109
    esz = int(size * 1.15)
    emoji_cache = {}

    def emoji_img(ch):
        if ch not in emoji_cache:
            im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((0, 0), ch, font=efont, embedded_color=True)
            im = im.crop(im.getbbox() or (0, 0, 1, 1)).resize((esz, esz), Image.LANCZOS)
            emoji_cache[ch] = im
        return emoji_cache[ch]

    def piece_w(p):
        return esz if _is_emoji(p) else font.getlength(p)

    def pieces(word):  # split a word into text runs and single emoji
        out, buf = [], ""
        for ch in word:
            if ch in "️‍":
                continue
            if _is_emoji(ch):
                if buf:
                    out.append(buf); buf = ""
                out.append(ch)
            else:
                buf += ch
        if buf:
            out.append(buf)
        return out

    space = font.getlength(" ")
    lines, cur, cur_w = [], [], 0
    for word in text.split():
        ps = pieces(word)
        ww = sum(piece_w(p) for p in ps) + 4 * (len(ps) - 1)
        if cur and cur_w + space + ww > max_w:
            lines.append((cur, cur_w)); cur, cur_w = [], 0
        cur_w += (space if cur else 0) + ww
        cur.append(ps)
    if cur:
        lines.append((cur, cur_w))

    line_h = int(size * 1.3)
    pad_x, pad_y = 34, 24
    box_w = int(max(w for _, w in lines)) + pad_x * 2
    box_h = line_h * len(lines) + pad_y * 2
    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    stroke = max(6, size // 9) if outline else 0
    if not outline:
        d.rounded_rectangle((0, 0, box_w - 1, box_h - 1), radius=26, fill=(255, 255, 255, 255))
    for li, (words, lw) in enumerate(lines):
        x = (box_w - lw) / 2
        y = pad_y + li * line_h
        for wi, ps in enumerate(words):
            if wi:
                x += space
            for pi, p in enumerate(ps):
                if pi:
                    x += 4
                if _is_emoji(p):
                    im = emoji_img(p)
                    img.alpha_composite(im, (int(x), int(y + (line_h - esz) / 2)))
                else:
                    if outline:
                        d.text((x, y + (line_h - size) / 2 - size * 0.08), p, font=font,
                               fill=color or (255, 255, 255, 255), stroke_width=stroke,
                               stroke_fill=(0, 0, 0, 255))
                    else:
                        d.text((x, y + (line_h - size) / 2 - size * 0.08), p,
                               font=font, fill=color or (0, 0, 0, 255))
                x += piece_w(p)
    img.save(out_path)
    return out_path


# ---------- ffmpeg filter ----------

def _frame_chain(style):
    if style == "crop":
        return (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")
    return (f"split=2[bg][fg];"
            f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},boxblur=20:2,eq=brightness=-0.08[bgb];"
            f"[fg]scale={W}:-2[fgs];[bgb][fgs]overlay=(W-w)/2:(H-h)/2")


def build(length, peaks, hook_peak, style, has_audio, has_caption, sub_times=(), zoom=False):
    """Returns (filter_complex, total_output_seconds, hook_range)."""
    # 1. hook: biggest moment first (skip if it's already near the start)
    hook = None
    if hook_peak is not None and hook_peak > 3:
        hs, he = max(0, hook_peak - 0.6), min(length, hook_peak + 0.9)
        hook = (hs, he)
    hd = (hook[1] - hook[0]) if hook else 0.0
    total = hd + length

    g = []
    if hook:
        g.append("[0:v]split=2[va][vb]")
        g.append(f"[va]trim={hook[0]:.2f}:{hook[1]:.2f},setpts=PTS-STARTPTS[hv]")
        g.append("[vb]setpts=PTS-STARTPTS[mv]")
        if has_audio:
            g.append("[0:a]asplit=2[aa][ab]")
            g.append(f"[aa]atrim={hook[0]:.2f}:{hook[1]:.2f},asetpts=PTS-STARTPTS[ha]")
            g.append("[ab]asetpts=PTS-STARTPTS[ma]")
            g.append("[hv][ha][mv][ma]concat=n=2:v=1:a=1[cv][ca0]")
        else:
            g.append("[hv][mv]concat=n=2:v=1:a=0[cv]")
    else:
        g.append("[0:v]setpts=PTS-STARTPTS[cv]")
        if has_audio:
            g.append("[0:a]asetpts=PTS-STARTPTS[ca0]")

    # 2. punch-in zoom on each hit (times on the output timeline)
    # off by default: the quick zoom pulses read as camera shake
    hits = [hd + p for p in peaks] if zoom else []
    if hook and zoom:
        hits.insert(0, hook_peak - hook[0])
    T = f"(in/{FPS})"
    env = "+".join(f"if(gte({T},{h:.2f})*lt({T},{h + 0.6:.2f}),1-({T}-{h:.2f})/0.6,0)"
                   for h in hits) or "0"
    zoom = f"1+0.16*min(1,{env})"
    zp = (f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':"
          f"y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS}")

    fr = _frame_chain(style)
    if style == "crop":
        g.append(f"[cv]fps={FPS},{fr},{zp}[z]")
    else:
        g.append(f"[cv]fps={FPS},{fr}[fr]")
        g.append(f"[fr]{zp}[z]")

    look = "eq=saturation=1.25:contrast=1.06,unsharp=5:5:0.6"
    flash = (f",drawbox=x=0:y=0:w=iw:h=ih:color=white@0.7:t=fill:"
             f"enable='between(t,{hd:.2f},{hd + 0.07:.2f})'") if hook else ""
    tail = "[v0]" if (has_caption or sub_times) else "[v]"
    g.append(f"[z]{look}{flash},setsar=1[lk]")
    # progress bar: a red strip sliding in from the left
    g.append(f"color=c=0xFF2D2D:s={W}x12:r={FPS}[bar]")
    g.append(f"[lk][bar]overlay=x='-w+w*t/{total:.2f}':y=H-12:shortest=1{tail}")
    last = "v0"
    if has_caption:
        g.append(f"[v0][1:v]overlay=(W-w)/2:H*0.11" + ("[vc]" if sub_times else "[v]"))
        last = "vc"
    # voice captions: one image input per chunk, after the title image
    first = 2 if has_caption else 1
    for i, (a, b) in enumerate(sub_times):
        out = "[v]" if i == len(sub_times) - 1 else f"[s{i}]"
        g.append(f"[{last}][{first + i}:v]overlay=(W-w)/2:H*0.70:"
                 f"enable='gte(t,{a + hd:.2f})*lt(t,{b + hd:.2f})'{out}")
        last = f"s{i}"
    if has_audio:
        g.append("[ca0]loudnorm=I=-14:TP=-1.5:LRA=11[a]")
    return ";".join(g), total, hook


# ---------- "grumpy" style (default) ----------
# Gradient condensed title on the blurred top band, a big 4:5 gameplay window,
# word-by-word voice captions with the spoken word in yellow, and a social
# handle bar with Twitch / TikTok / Instagram / YouTube icons.

ROOT = Path(__file__).resolve().parent
ANTON = ROOT / "fonts" / "Anton-Regular.ttf"
MONTSERRAT = ROOT / "fonts" / "Montserrat.ttf"
ICONS = ROOT / "assets" / "icons"
G_TOP, G_H = 328, 1350            # gameplay window: y position and height (1080 wide)
TITLE_Y, CAPTION_Y, HANDLE_Y = 240, 1445, 1676   # vertical centers
GRADIENT = [(0.0, (61, 99, 255)), (0.35, (160, 92, 255)),
            (0.65, (255, 79, 163)), (1.0, (255, 164, 92))]


def _wrap(words, font, max_w, space):
    lines, cur = [], []
    for w in words:
        if cur and font.getlength(" ".join(cur + [w])) > max_w:
            lines.append(cur); cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def _shadow(img, offset=(0, 7), blur=6, alpha=170):
    from PIL import Image, ImageFilter
    a = img.getchannel("A").point(lambda v: v * alpha // 255)
    sh = Image.new("RGBA", img.size, (10, 6, 25, 0))
    sh.putalpha(a)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(sh, offset)
    out.alpha_composite(img)
    return out


def gradient_title_png(text, out_path, size=68, max_w=520):
    """Uppercase condensed title with a blue > purple > pink > orange gradient."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(ANTON), size)
    text = text.replace("\ufe0f", "").replace("\u200d", "")
    # emoji stay in the title as images (Apple ones from assets/emoji/ when there)
    emoji = {}
    words = []
    for w_ in text.split():
        core = "".join(c for c in w_ if not _is_emoji(c))
        em = "".join(c for c in w_ if _is_emoji(c))
        if core:
            words.append(core.upper())
        if em:
            emoji[em] = _emoji_img(em, int(size * 0.95))
            words.append(em)
    space = font.getlength(" ")

    def wlen(t):
        ws = t.split(" ")
        return sum(emoji[x].width if x in emoji else font.getlength(x) for x in ws) + space * (len(ws) - 1)
    lines = _wrap(words, _Measured(font, wlen), max_w, space)
    lh = int(size * 1.12)
    pad = 24
    w = int(max(wlen(" ".join(l)) for l in lines)) + pad * 2
    h = lh * len(lines) + pad * 2
    mask = Image.new("L", (w, h), 0)
    edge = Image.new("L", (w, h), 0)
    dm, de = ImageDraw.Draw(mask), ImageDraw.Draw(edge)
    pasted = []
    for i, l in enumerate(lines):
        x, y = (w - wlen(" ".join(l))) / 2, pad + i * lh - size * 0.12
        for word in l:
            if word in emoji:
                pasted.append((emoji[word], int(x), int(pad + i * lh + (lh - emoji[word].height) / 2 - size * 0.04)))
                x += emoji[word].width + space
                continue
            de.text((x, y), word, font=font, fill=255, stroke_width=5, stroke_fill=255)
            dm.text((x, y), word, font=font, fill=255)
            x += font.getlength(word) + space
    ys, xs = np.mgrid[0:h, 0:w]
    t = np.clip(0.5 * xs / w + 0.5 * ys / h, 0, 1)
    rgb = np.zeros((h, w, 3))
    for (a, ca), (b, cb) in zip(GRADIENT, GRADIENT[1:]):
        m = (t >= a) & (t <= b)
        f = ((t - a) / (b - a))[m][:, None]
        rgb[m] = np.array(ca) + (np.array(cb) - np.array(ca)) * f
    fill = Image.fromarray(rgb.astype("uint8")).convert("RGBA")
    fill.putalpha(mask)
    img = Image.new("RGBA", (w, h), (27, 18, 48, 0))
    img.putalpha(edge)                       # dark outline
    img = Image.composite(Image.new("RGBA", (w, h), (27, 18, 48, 255)), img, edge)
    img.alpha_composite(fill)
    for e, ex, ey in pasted:
        img.alpha_composite(e, (ex, max(0, ey)))
    _shadow(img).save(out_path)
    return out_path


EMOJI_FONT = Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf")


def _is_emoji(word):
    return any(ord(c) >= 0x1F000 or 0x2600 <= ord(c) < 0x2800 for c in word)


def _emoji_img(word, height):
    """Emoji image: an Apple one from assets/emoji/<codepoint>.png if it's there,
    otherwise drawn with the colour emoji font (it only draws at size 109)."""
    from PIL import Image, ImageDraw, ImageFont
    png = Path(__file__).parent / "assets" / "emoji" / ("-".join(f"{ord(c):x}" for c in word) + ".png")
    if png.exists():
        im = Image.open(png).convert("RGBA")
        im = im.crop(im.getbbox())
        return im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)
    f = ImageFont.truetype(str(EMOJI_FONT), 109)
    w = int(f.getlength(word)) + 8
    im = Image.new("RGBA", (w, 136), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4, 0), word, font=f, embedded_color=True)
    im = im.crop(im.getbbox())
    return im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)


class _Measured:
    """Font stand-in for _wrap() that measures emoji by their image width."""
    def __init__(self, font, length):
        self.font, self.getlength = font, length


def karaoke_png(words, hi, out_path, size=66, box=(1080, 260)):
    """One caption frame: the chunk in white, the word being said in yellow."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(MONTSERRAT), size)
    try:
        font.set_variation_by_name("Black")
    except Exception:
        pass
    words = [w.upper() for w in words]
    space = font.getlength(" ")
    emoji = {w: _emoji_img(w, int(size * 1.15)) for w in words if _is_emoji(w)}
    measure = font.getlength
    def font_len(text):     # works on one word or a joined line
        ws = text.split(" ")
        return (sum(emoji[w].width if w in emoji else measure(w) for w in ws)
                + space * (len(ws) - 1))
    lines = _wrap(words, _Measured(font, font_len), 940, space)
    img = Image.new("RGBA", box, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lh = int(size * 1.18)
    y0 = (box[1] - lh * len(lines)) / 2
    k = 0
    for li, l in enumerate(lines):
        x = (box[0] - sum(font_len(w) for w in l) - space * (len(l) - 1)) / 2
        for w in l:
            if w in emoji:      # colour emoji pasted as an image
                e = emoji[w]
                img.alpha_composite(e, (int(x), int(y0 + li * lh + (lh - e.height) / 2 - size * 0.08)))
                x += e.width + space
                k += 1
                continue
            color = (255, 210, 30, 255) if k == hi else (255, 255, 255, 255)
            d.text((x, y0 + li * lh), w, font=font, fill=color,
                   stroke_width=4, stroke_fill=(0, 0, 0, 255))
            x += font.getlength(w) + space
            k += 1
    _shadow(img, offset=(0, 6), blur=5, alpha=150).save(out_path)
    return out_path


def handle_png(handle, out_path, icons=("twitch", "tiktok", "instagram", "youtube")):
    """Dark rounded bar with app icons and your @handle."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(ANTON), 54)
    tile, gap, pad, h = 52, 9, 14, 74
    tw = font.getlength(handle)
    w = int(pad + len(icons) * (tile + gap) + 10 + tw + pad + 6)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w - 1, h - 1), radius=26,
                                          fill=(18, 16, 28, 200))
    x = pad
    for n in icons:
        im = Image.open(ICONS / f"{n}.png").convert("RGBA").resize((tile, tile), Image.LANCZOS)
        img.alpha_composite(im, (x, (h - tile) // 2))
        x += tile + gap
    ImageDraw.Draw(img).text((x + 10, h / 2), handle, font=font, fill="white", anchor="lm")
    img.save(out_path)
    return out_path


def caption_track(entries, total, hd, tmpdir):
    """Write a concat list that plays caption frames at the right times.
    entries: [(words, hi, start, end)] on the main timeline; hd = hook length."""
    from PIL import Image
    tmpdir = Path(tmpdir)
    tmpdir.mkdir(parents=True, exist_ok=True)
    blank = tmpdir / "blank.png"
    Image.new("RGBA", (1080, 260), (0, 0, 0, 0)).save(blank)
    rows, t = [], 0.0
    for i, (words, hi, a, b) in enumerate(entries):
        a, b = a + hd, min(b + hd, total)
        if b <= t + 0.02:
            continue
        a = max(a, t)
        if a > t:
            rows.append((blank, a - t))
        f = tmpdir / f"k{i:04d}.png"
        karaoke_png(words, hi, f)
        rows.append((f, b - a))
        t = b
    rows.append((blank, max(0.1, total - t)))
    lst = tmpdir / "captions.txt"
    with open(lst, "w") as fh:
        for f, d in rows:
            fh.write(f"file '{f}'\nduration {d:.3f}\n")
        fh.write(f"file '{rows[-1][0]}'\n")
    return lst


def hook_range(hook_peak, length):
    """(start, end) of the opening payoff clip, or None."""
    if hook_peak is None or hook_peak <= 3:
        return None
    return (max(0, hook_peak - 0.6), min(length, hook_peak + 0.9))


def build_grumpy(length, hook_peak, has_audio, title_in=None, track_in=None, handle_in=None,
                 fg_in=None, hook_in=None, fg_hook_in=None, facecam=None, handle_seam=False):
    """Filter graph for the grumpy style. Returns (filter_complex, total, hook).
    *_in are ffmpeg input indexes (None = not used)."""
    # The hook is read as its own input (hook_in = the same file, seeked to the
    # hook). Splitting one input instead makes ffmpeg hold every frame before
    # a late hook in memory (9+ GB for a hook near the end of a minute).
    hook = hook_range(hook_peak, length)
    if hook and hook_in is None:
        hook = None
    hd = (hook[1] - hook[0]) if hook else 0.0
    total = hd + length
    g = []
    if hook:
        g.append(f"[{hook_in}:v]setpts=PTS-STARTPTS[hv]")
        g.append("[0:v]setpts=PTS-STARTPTS[mv]")
        if has_audio:
            g.append(f"[{hook_in}:a]asetpts=PTS-STARTPTS[ha]")
            g.append("[0:a]asetpts=PTS-STARTPTS[ma]")
            g.append("[hv][ha][mv][ma]concat=n=2:v=1:a=1[cv][ca0]")
        else:
            g.append("[hv][mv]concat=n=2:v=1:a=0[cv]")
    else:
        g.append("[0:v]setpts=PTS-STARTPTS[cv]")
        if has_audio:
            g.append("[0:a]asetpts=PTS-STARTPTS[ca0]")
    if fg_in is not None:      # AI-upscaled gameplay window, cut the same way
        if hook:
            g.append(f"[{fg_hook_in}:v]setpts=PTS-STARTPTS[fha]")
            g.append(f"[{fg_in}:v]setpts=PTS-STARTPTS[fmb]")
            g.append("[fha][fmb]concat=n=2:v=1:a=0[cfg]")
        else:
            g.append(f"[{fg_in}:v]setpts=PTS-STARTPTS[cfg]")
    # blurred full-screen background + a big 4:5 gameplay window
    look = "eq=saturation=1.2:contrast=1.05"
    if fg_in is not None:
        g.append(f"[cv]fps={FPS},{look}[bg]")
        g.append(f"[cfg]fps={FPS},{look},scale={W}:{G_H},setsar=1[fgs]")
    else:
        g.append(f"[cv]fps={FPS},{look},unsharp=5:5:0.5,split=2[bg][fg]")
        if not facecam:
            g.append(f"[fg]crop='min(iw,ih*4/5)':ih,scale={W}:{G_H}[fgs]")
    if facecam:   # streamer cam full width on top, gameplay fills the rest
        cw, ch, cx, cy = (int(x) for x in facecam.split(":"))
        cam_h = round(W * ch / cw / 2) * 2
        g.append("[bg]null[camsrc]")
        g.append(f"[camsrc]crop={cw}:{ch}:{cx}:{cy},scale={W}:{cam_h}:flags=lanczos,"
                 f"unsharp=5:5:0.8,setsar=1[cam]")
        if fg_in is not None:
            g.append(f"[fgs]scale={W}:{H - cam_h},setsar=1[gw]")
        else:
            g.append(f"[fg]crop='trunc(ih*{W}/{H - cam_h}/2)*2':ih,scale={W}:{H - cam_h},setsar=1[gw]")
        g.append("[cam][gw]vstack=inputs=2,setsar=1[base]")
    else:
        g.append(f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                 f"boxblur=24:2,eq=brightness=-0.12[bgb]")
        g.append(f"[bgb][fgs]overlay=0:{G_TOP},setsar=1[base]")
    if hook:   # quick white flash where the hook cuts back to the start
        g.append(f"[base]drawbox=x=0:y=0:w=iw:h=ih:color=white@0.7:t=fill:"
                 f"enable='between(t,{hd:.2f},{hd + 0.07:.2f})'[base2]")
    last = "base2" if hook else "base"
    steps = []
    seam = (round(W * int(facecam.split(":")[1]) / int(facecam.split(":")[0]) / 2) * 2
            if facecam else None)
    on_seam = handle_seam and seam is not None and handle_in is not None
    if title_in is not None:     # with a cam on top the title sits on the seam below it
        ty = (seam + 90 if on_seam else seam) if seam else TITLE_Y   # handle on the seam: title just under it
        steps.append((title_in, f"(W-w)/2:{ty}-h/2"))
    if handle_in is not None:    # handle_seam: between the cam and the gameplay
        steps.append((handle_in, f"(W-w)/2:{seam if on_seam else HANDLE_Y}-h/2"))
    if track_in is not None:
        steps.append((f"{track_in}", f"0:{CAPTION_Y}-h/2"))
    for i, (idx, pos) in enumerate(steps):
        src = f"[{idx}:v]"
        if str(idx) == str(track_in):
            g.append(f"[{idx}:v]fps={FPS},format=rgba[trk]")
            src = "[trk]"
        out = "[v]" if i == len(steps) - 1 else f"[o{i}]"
        g.append(f"[{last}]{src}overlay={pos}:eof_action=pass{out}")
        last = f"o{i}"
    if not steps:
        g.append(f"[{last}]null[v]")
    if has_audio:
        g.append("[ca0]loudnorm=I=-14:TP=-1.5:LRA=11[a]")
    return ";".join(g), total, hook
