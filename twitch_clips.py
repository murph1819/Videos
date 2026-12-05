#!/usr/bin/env python3
"""Pull clips from a Twitch channel and turn them into shorts.

Usage examples:
  python3 twitch_clips.py YOUR_CHANNEL                    # top 5 clips from the last 7 days
  python3 twitch_clips.py YOUR_CHANNEL --range 24h --top 3
  python3 twitch_clips.py YOUR_CHANNEL --range 30d --top 10 --viral
  python3 twitch_clips.py YOUR_CHANNEL --list             # just show clips, don't download
  python3 twitch_clips.py https://clips.twitch.tv/SomeClipSlug --viral --title "chat 😭"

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


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("channel", help="your Twitch username, or a single clip link")
    p.add_argument("--range", choices=list(RANGES), default="7d",
                   help="time window for top clips (default 7d)")
    p.add_argument("--top", type=int, default=5, help="how many clips (default 5)")
    p.add_argument("--list", action="store_true", help="only list clips")
    p.add_argument("--viral", action="store_true", help="use the viral edit style")
    p.add_argument("--style", choices=["blur", "crop"], default="blur")
    p.add_argument("--title", help="caption for every short (default: none)")
    p.add_argument("--clip-title", action="store_true",
                   help="use each clip's Twitch title as its caption")
    a = p.parse_args()

    if a.channel.startswith(("http://", "https://")):
        clips = [{"url": a.channel, "title": "", "view_count": None}]
    else:
        clips = list_clips(a.channel.lstrip("@").lower(), a.range, a.top)
        if not clips:
            sys.exit("  no clips found in that time range")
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
                               style=a.style, viral=a.viral)
        ms.make_short(path, args)


if __name__ == "__main__":
    main()
