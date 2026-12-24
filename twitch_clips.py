#!/usr/bin/env python3
"""Pull clips from a Twitch channel and turn them into shorts.

Usage examples:
  python3 twitch_clips.py YOUR_CHANNEL                    # top 5 clips from the last 7 days
  python3 twitch_clips.py YOUR_CHANNEL --range 24h --top 3
  python3 twitch_clips.py YOUR_CHANNEL --range 30d --top 10 --viral
  python3 twitch_clips.py YOUR_CHANNEL --list             # just show clips, don't download
  python3 twitch_clips.py https://clips.twitch.tv/SomeClipSlug --viral --title "chat 😭"

  # No clips? Pull highlights straight from your past broadcasts:
  python3 twitch_clips.py YOUR_CHANNEL --streams 3            # 3 best moments from each of last 3 streams
  python3 twitch_clips.py YOUR_CHANNEL --streams 1 --per-stream 5 --viral
  python3 twitch_clips.py https://www.twitch.tv/videos/123456 --viral
  python3 twitch_clips.py https://www.twitch.tv/videos/123456 --at 33:17-33:56 --viral --title "💀"
  python3 twitch_clips.py https://www.twitch.tv/videos/123456 --at 17:50-17:58,19:38-19:58 --viral  # montage

Clips are saved in Clips/twitch/, shorts in Finished/. Nothing is uploaded or pushed.
Already-processed clips are skipped, so it's safe to run again.
"""
import argparse
import sys
from types import SimpleNamespace

import make_short as ms

TWITCH_DIR = ms.CLIPS / "twitch"
RANGES = {"24h": "24hr", "7d": "7d", "30d": "30d", "all": "all"}


def _ydl(extra=None):
    try:
        import yt_dlp
    except ImportError:
        sys.exit("yt-dlp isn't installed. Run:  pip install yt-dlp")
    opts = {"quiet": True, "no_warnings": True, "noprogress": True,
            "logger": ms._QuietLogger()}
    opts.update(extra or {})
    return yt_dlp.YoutubeDL(opts)


def _fail(e):
    lines = [l.replace("ERROR:", "").strip() for l in str(e).splitlines()]
    msg = next((l for l in lines if l), "unknown error")
    if "403" in msg and "proxy" in msg.lower():
        msg = "this network blocks Twitch"
    sys.exit(f"  failed: {msg[:200]}")


def list_clips(channel, rng, top):
    """Most-viewed clips for a channel in the given time range."""
    url = f"https://www.twitch.tv/{channel}/clips?filter=clips&range={RANGES[rng]}"
    print(f"> finding top clips on twitch.tv/{channel} ({rng})")
    try:
        with _ydl({"extract_flat": True, "playlistend": max(top * 3, 20)}) as y:
            info = y.extract_info(url, download=False)
    except Exception as e:
        _fail(e)
    clips = [c for c in (info.get("entries") or []) if c]
    clips.sort(key=lambda c: c.get("view_count") or 0, reverse=True)
    return clips[:top]


def download_clip(url):
    TWITCH_DIR.mkdir(parents=True, exist_ok=True)
    opts = {"outtmpl": str(TWITCH_DIR / "%(title).50B [%(id)s].%(ext)s"),
            "format": "best[height<=1080]/best", "restrictfilenames": True}
    try:
        with _ydl(opts) as y:
            info = y.extract_info(url, download=False)
            path = ms.Path(y.prepare_filename(info))
            if path.exists():
                print(f"  already have {path.name}")
                return path, info
            y.process_info(info)
    except Exception as e:
        _fail(e)
    print(f"  saved {path.relative_to(ms.ROOT)}")
    return path, info


# ---------- past broadcasts (VODs) ----------

def list_streams(channel, n):
    url = f"https://www.twitch.tv/{channel}/videos?filter=archives&sort=time"
    print(f"> finding last {n} broadcasts on twitch.tv/{channel}")
    try:
        with _ydl({"extract_flat": True, "playlistend": n}) as y:
            info = y.extract_info(url, download=False)
    except Exception as e:
        _fail(e)
    return [v["url"] for v in (info.get("entries") or []) if v][:n]


def _per_second_energy(audio_path):
    import array, subprocess
    rate = 8000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio_path), "-ac", "1",
                          "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    smp = array.array("h")
    smp.frombytes(raw[: len(raw) - len(raw) % 2])
    return [sum(x * x for x in smp[i:i + rate:16]) / max(1, len(smp[i:i + rate:16]))
            for i in range(0, len(smp), rate)]


def find_highlights(energy, length, count, skip_start=60):
    """Start times of the `count` loudest non-overlapping `length`-second windows."""
    L = int(length)
    if len(energy) <= L:
        return [0]
    sums, cur = [], sum(energy[:L])
    for st in range(len(energy) - L + 1):
        if st:
            cur += energy[st + L - 1] - energy[st - 1]
        sums.append(cur)
    picks = []
    for st in sorted(range(len(sums)), key=lambda i: sums[i], reverse=True):
        if st < skip_start and len(sums) > skip_start + L:
            continue
        if all(abs(st - q) >= L + 5 for q in picks):
            picks.append(st)
        if len(picks) == count:
            break
    return sorted(picks)


def _ffmpeg_proxy_opts():
    """ffmpeg (used for partial downloads) ignores HTTPS_PROXY, so pass it on
    explicitly when there is one (e.g. in a cloud sandbox)."""
    import os
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not proxy:
        return {}
    args = ["-http_proxy", proxy]
    ca = os.environ.get("SSL_CERT_FILE") or "/root/.ccr/ca-bundle.crt"
    if os.path.exists(ca):
        args += ["-ca_file", ca]
    return {"external_downloader_args": {"ffmpeg_i": args}}


def download_section(url, a, b):
    """Download only [a, b] seconds of a broadcast in HD."""
    import yt_dlp
    TWITCH_DIR.mkdir(parents=True, exist_ok=True)
    vid = url.rstrip("/").split("/")[-1]
    out = TWITCH_DIR / f"streamv{vid}_{int(a) // 3600:d}h{int(a) % 3600 // 60:02d}m{int(a) % 60:02d}s.mp4"
    if out.exists():
        # reuse only if it covers this exact range (same start, same length
        # plus up to ~4s of keyframe pre-roll; a longer file ends later and would be cut wrong); otherwise download again
        import make_short as ms
        if (b - a) <= ms.duration_of(out) <= (b - a) + 4:
            print(f"  already have {out.name}")
            return out
        out.unlink()
    print(f"  downloading {int(a) // 60}:{int(a) % 60:02d} - {int(b) // 60}:{int(b) % 60:02d} in HD")
    try:
        with _ydl({**_ffmpeg_proxy_opts(), "format": "1080p/best[height<=1080]/best",
                   "outtmpl": str(out.with_suffix(".%(ext)s")),
                   "download_ranges": yt_dlp.utils.download_range_func(None, [(a, b)]),
                   "merge_output_format": "mp4"}) as y:
            y.download([url])
    except Exception as e:
        _fail(e)
    return out


def join_parts(parts, ranges, speeds=None):
    """Join downloaded sections into one montage clip (trimmed exactly), with an
    optional speed-up per section."""
    speeds = speeds or [1.0] * len(parts)
    import subprocess
    out = parts[0].with_name(parts[0].stem + f"_montage{len(parts)}.mp4")
    out.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    g = []
    for i, (p, (st, en)) in enumerate(zip(parts, ranges)):
        cmd += ["-i", str(p)]
        # sections are downloaded from the nearest keyframe, so trim from the end
        sp = speeds[i]
        g.append(f"[{i}:v]trim=start={max(0, ms.duration_of(p) - (en - st)):.2f},"
                 f"setpts=(PTS-STARTPTS)/{sp},fps=30,scale=1920:1080,setsar=1[v{i}];"
                 f"[{i}:a]atrim=start={max(0, ms.duration_of(p) - (en - st)):.2f},"
                 f"asetpts=PTS-STARTPTS,atempo={sp},aresample=48000[a{i}]")
    g.append("".join(f"[v{i}][a{i}]" for i in range(len(parts))) +
             f"concat=n={len(parts)}:v=1:a=1[v][a]")
    cmd += ["-filter_complex", ";".join(g), "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", str(out)]
    subprocess.run(cmd, check=True)
    print(f"  joined {len(parts)} parts into {out.name}")
    return out


def stream_highlights(url, per_stream, length):
    """Download a broadcast's audio, find the loudest moments, then download
    only those sections in HD. Returns list of (clip_path, title)."""
    import yt_dlp
    work = TWITCH_DIR / ".audio"
    work.mkdir(parents=True, exist_ok=True)
    try:
        with _ydl() as y:
            meta = y.extract_info(url, download=False)
    except Exception as e:
        _fail(e)
    vid, title = meta["id"], meta.get("title") or ""
    print(f"> broadcast {vid}: {title[:60]} ({(meta.get('duration') or 0) / 60:.0f} min)")
    audio = work / f"{vid}.m4a"
    if not audio.exists():
        print("  downloading audio to find the best moments...")
        try:
            with _ydl({"format": "Audio_Only/worstaudio/worst",
                       "outtmpl": str(work / f"{vid}.%(ext)s")}) as y:
                info = y.extract_info(url, download=True)
                got = ms.Path(y.prepare_filename(info))
                if got != audio:
                    got.rename(audio)
        except Exception as e:
            _fail(e)
    starts = find_highlights(_per_second_energy(audio), length, per_stream)
    clips = []
    for st in starts:
        a, b = max(0, st - 1), st + length + 1
        out = TWITCH_DIR / f"stream{vid}_{st // 3600:d}h{st % 3600 // 60:02d}m{st % 60:02d}s.mp4"
        clips.append((out, title))
        if out.exists():
            print(f"  already have {out.name}")
            continue
        print(f"  downloading {st // 60}:{st % 60:02d} - {(st + int(length)) // 60}:"
              f"{(st + int(length)) % 60:02d} in HD")
        try:
            with _ydl({**_ffmpeg_proxy_opts(), "format": "1080p/best[height<=1080]/best",
                       "outtmpl": str(out.with_suffix(".%(ext)s")),
                       "download_ranges": yt_dlp.utils.download_range_func(None, [(a, b)]),
                       "merge_output_format": "mp4"}) as y:
                y.download([url])
        except Exception as e:
            _fail(e)
    return clips


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("channel", help="your Twitch username, or a single clip link")
    p.add_argument("--range", choices=list(RANGES), default="7d",
                   help="time window for top clips (default 7d)")
    p.add_argument("--top", type=int, default=5, help="how many clips (default 5)")
    p.add_argument("--list", action="store_true", help="only list clips")
    p.add_argument("--viral", action="store_true", help="use the viral edit style")
    p.add_argument("--style", choices=["grumpy", "blur", "crop"], default="grumpy",
                   help="grumpy (default) = gradient title, big gameplay window, word-by-word "
                        "voice captions and @handle bar")
    p.add_argument("--handle", default="@GRUMPYCHEES_",
                   help='handle shown with the app icons; "" to hide it')
    p.add_argument("--no-captions", action="store_true", help="no voice captions")
    p.add_argument("--ai-enhance", action="store_true",
                   help="AI-upscale the gameplay (sharper, but ~1.5 h per minute of video)")
    p.add_argument("--title", help="caption for every short (default: none)")
    p.add_argument("--clip-title", action="store_true",
                   help="use each clip's Twitch title as its caption")
    p.add_argument("--streams", type=int, metavar="N",
                   help="pull highlights from your last N broadcasts instead of clips")
    p.add_argument("--per-stream", type=int, default=3,
                   help="highlights per broadcast (default 3)")
    p.add_argument("--length", type=float, default=30,
                   help="seconds per highlight from broadcasts (default 30)")
    p.add_argument("--at", metavar="START-END",
                   help="cut an exact part of a broadcast, e.g. 33:17-33:56")
    p.add_argument("--handle-seam", action="store_true",
                   help="with --facecam: put the @handle bar on the seam between cam and gameplay")
    p.add_argument("--facecam", metavar="W:H:X:Y",
                   help="put this part of the frame (your cam) full width on top, e.g. 384:224:1456:48")
    p.add_argument("--caption-style", choices=["box", "outline"], default="box",
                   help="box = black text on white box; outline = heavy white text, black outline")
    p.add_argument("--title-font", help="title font: a .ttf path or Anton / LuckiestGuy / Bangers")
    p.add_argument("--title-color", help="title text color, e.g. yellow or #FFD600")
    p.add_argument("--punch-in", action="store_true",
                   help="zoom pulses on loud hits (off by default: looks like camera shake)")
    p.add_argument("--no-hook", action="store_true",
                   help="don't open on the payoff moment; start from the beginning")
    p.add_argument("--voice-captions", action="store_true",
                   help="add captions of what you say (speech-to-text)")
    p.add_argument("--subs", metavar="FILE.json",
                   help="captions to use instead of speech-to-text: [[text, start, end], ...]")
    p.add_argument("--fix", action="append", metavar="HEARD=MEANT",
                   help='correct a misheard caption phrase, e.g. --fix "right air=right there"')
    p.add_argument("--hook", metavar="TIME",
                   help="with --at: the payoff moment to open the short on, e.g. 33:29")
    a = p.parse_args()

    if a.at:
        if "/videos/" not in a.channel:
            sys.exit("--at needs a broadcast link like https://www.twitch.tv/videos/123")
        ranges, speeds = [], []
        for r in a.at.split(","):           # "3:02-3:39" or "3:02-3:39x2" (2x speed)
            r, _, sp = r.partition("x")
            ranges.append(tuple(ms.parse_time(x) for x in r.split("-")))
            speeds.append(float(sp) if sp else 1.0)
        parts = [download_section(a.channel, st, en) for st, en in ranges]
        hook_abs = ms.parse_time(a.hook) if a.hook else None
        hook, offset = None, 0.0   # map the hook time onto the joined timeline
        for (st, en), sp in zip(ranges, speeds):
            if hook_abs is not None and st <= hook_abs <= en:
                hook = offset + (hook_abs - st) / sp
            offset += (en - st) / sp
        path = (parts[0] if len(parts) == 1 and speeds[0] == 1
                else join_parts(parts, ranges, speeds))
        subs, karaoke = [], []
        if a.style == "grumpy" and not a.subs and not a.no_captions:
            import voice     # word-by-word captions, each part at normal speed
            print("  transcribing your voice...")
            fixes = dict(f.split("=", 1) for f in (a.fix or []))
            allw, t0 = [], 0.0
            for p_, (st, en), sp in zip(parts, ranges, speeds):
                pre = max(0, ms.duration_of(p_) - (en - st))
                for w, x, y, pr in voice.words(p_, skip=pre, length=en - st):
                    allw.append((w, t0 + x / sp, t0 + min(y, en - st) / sp, pr))
                t0 += (en - st) / sp
            karaoke = voice.karaoke(allw, fixes=fixes)
        if a.subs:              # hand-written captions: JSON [[text, start, end], ...]
            import json
            subs = [tuple(x) for x in json.load(open(a.subs))]
        elif a.voice_captions:     # transcribe each part at normal speed, then map times
            import voice
            print("  transcribing your voice...")
            fixes = dict(f.split("=", 1) for f in (a.fix or []))
            t0 = 0.0
            for p_, (st, en), sp in zip(parts, ranges, speeds):
                pre = max(0, ms.duration_of(p_) - (en - st))
                for text, x, y in voice.chunks(voice.words(p_, skip=pre, length=en - st),
                                               fixes=fixes):
                    subs.append((text, t0 + x / sp, t0 + min(y, en - st) / sp))
                t0 += (en - st) / sp
            for text, x, y in subs:
                print(f"    {x:5.1f}s  {text}")
        ms.make_short(path, SimpleNamespace(start="0", end=None, length=offset, title=a.title,
                                            style=a.style, viral=a.viral, hook=hook,
                                            no_hook=a.no_hook, caption_style=a.caption_style,
                                            subs=subs, title_font=a.title_font,
                                            title_color=a.title_color,
                                            punch_in=a.punch_in, karaoke=karaoke,
                                            handle=a.handle, no_captions=a.no_captions,
                                            ai_enhance=a.ai_enhance, facecam=a.facecam, handle_seam=a.handle_seam))
        return

    if a.streams or "/videos/" in a.channel:
        urls = ([a.channel] if "/videos/" in a.channel
                else list_streams(a.channel.lstrip("@").lower(), a.streams))
        if not urls:
            sys.exit("  no past broadcasts found")
        for u in urls:
            for path, stitle in stream_highlights(u, a.per_stream, a.length):
                out = ms.FINISHED / f"{path.stem}_short.mp4"
                if out.exists():
                    print(f"  short already made: {out.name}")
                    continue
                title = a.title or (stitle if a.clip_title else None)
                ms.make_short(path, SimpleNamespace(start="0", end=None, length=a.length + 2,
                                                    title=title, style=a.style, viral=a.viral,
                                                    handle=a.handle, no_captions=a.no_captions,
                                            ai_enhance=a.ai_enhance))
        return

    if a.channel.startswith(("http://", "https://")):
        clips = [{"url": a.channel, "title": "", "view_count": None}]
    else:
        clips = list_clips(a.channel.lstrip("@").lower(), a.range, a.top)
        if not clips:
            sys.exit("  no clips found in that time range. Try --streams 3 to pull "
                     "highlights from your past broadcasts instead.")
        for i, c in enumerate(clips, 1):
            views = c.get("view_count")
            print(f"  {i}. {c.get('title') or c.get('id')}"
                  f"{f'  ({views:,} views)' if views else ''}")
        if a.list:
            return

    for c in clips:
        path, info = download_clip(c.get("url") or c.get("webpage_url"))
        out = ms.FINISHED / f"{path.stem}_short.mp4"
        if out.exists():
            print(f"  short already made: {out.name}")
            continue
        title = a.title or (info.get("title") if a.clip_title else None)
        # Twitch clips are already the highlight (max 60s), so keep all of it
        args = SimpleNamespace(start="0", end=None, length=60, title=title,
                               style=a.style, viral=a.viral, handle=a.handle,
                               no_captions=a.no_captions)
        ms.make_short(path, args)


if __name__ == "__main__":
    main()
