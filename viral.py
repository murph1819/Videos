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
