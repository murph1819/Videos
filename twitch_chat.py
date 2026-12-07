#!/usr/bin/env python3
"""Show who said what in the chat of your past Twitch broadcasts.

Usage:
  python3 twitch_chat.py grumpychees_                       # chat from your last 5 broadcasts
  python3 twitch_chat.py grumpychees_ --streams 10          # last 10 broadcasts
  python3 twitch_chat.py https://www.twitch.tv/videos/2949263511
  python3 twitch_chat.py grumpychees_ --save                # also save to Chat/<id>.txt

Each line shows the time in the stream, the real date/time (UTC), the
username and the message. Messages from accounts Twitch has since banned or
deleted (usually spam bots) show as "(deleted/banned account)".
Only works while Twitch still keeps the broadcast.
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"   # Twitch's public web client id
COMMENTS_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"


def _page(video_id, cursor=None):
    var = {"videoID": video_id}
    var.update({"cursor": cursor} if cursor else {"contentOffsetSeconds": 0})
    body = json.dumps([{"operationName": "VideoCommentsByOffsetOrCursor", "variables": var,
                        "extensions": {"persistedQuery": {"version": 1,
                                                          "sha256Hash": COMMENTS_HASH}}}])
    req = urllib.request.Request("https://gql.twitch.tv/gql", body.encode(),
                                 {"Client-Id": CLIENT_ID, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)[0]
    video = (data.get("data") or {}).get("video")
    if video is None:
        raise RuntimeError("broadcast not found (deleted, expired or subscriber-only)")
    return video["comments"]


def chat(video_id):
    """[(seconds_into_stream, created_at, username, message)] for one broadcast."""
    out, cursor = [], None
    while True:
        c = _page(video_id, cursor)
        edges = c["edges"]
        for e in edges:
            n = e["node"]
            who = (n.get("commenter") or {}).get("login") or "(deleted/banned account)"
            msg = "".join(f["text"] for f in n["message"]["fragments"])
            out.append((n["contentOffsetSeconds"], n["createdAt"], who, msg))
        if not c["pageInfo"]["hasNextPage"] or not edges:
            return out
        cursor = edges[-1]["cursor"]


def _hms(t):
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="your Twitch username or a broadcast link")
    p.add_argument("--streams", type=int, default=5, help="how many recent broadcasts (default 5)")
    p.add_argument("--save", action="store_true", help="also save each chat to Chat/<id>.txt")
    a = p.parse_args()

    m = re.search(r"/videos/(\d+)", a.target)
    if m:
        ids = [m.group(1)]
    else:
        import twitch_clips
        urls = twitch_clips.list_streams(a.target.lstrip("@").lower(), a.streams)
        ids = [re.search(r"(\d+)$", u).group(1) for u in urls]
        if not ids:
            sys.exit("  no past broadcasts found")

    for vid in ids:
        print(f"\n== broadcast {vid}  (https://www.twitch.tv/videos/{vid})")
        try:
            msgs = chat(vid)
        except (urllib.error.URLError, RuntimeError, KeyError) as e:
            print(f"  couldn't get chat: {e}")
            continue
        lines = [f"{_hms(t)}  {when[:16].replace('T', ' ')}  {who}: {msg}"
                 for t, when, who, msg in msgs]
        for line in lines:
            print("  " + line)
        people = {who for _, _, who, _ in msgs}
        print(f"  {len(msgs)} messages from {len(people)} chatter(s)" if msgs
              else "  no chat messages")
        if a.save:
            d = ROOT / "Chat"
            d.mkdir(exist_ok=True)
            (d / f"{vid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"  saved Chat/{vid}.txt")


if __name__ == "__main__":
    main()
