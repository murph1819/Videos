# GTA 6 Shorts Maker

Turns gameplay clips into vertical 1080x1920 shorts for YouTube Shorts, TikTok and Reels.

1. Put your raw clips in `Clips/`, **or** just give it a link
   (YouTube, Instagram, TikTok, Twitch, X, ...). Needs `pip install yt-dlp`.
2. Run one of these:

```bash
python3 make_short.py Clips/myclip.mp4                         # auto-picks the loudest 30s
python3 make_short.py Clips/myclip.mp4 --length 45             # loudest 45s
python3 make_short.py Clips/myclip.mp4 --start 1:12 --end 1:40 # exact part
python3 make_short.py Clips/myclip.mp4 --title "NO WAY"        # caption at top
python3 make_short.py Clips/myclip.mp4 --style crop            # zoomed full-screen
python3 make_short.py Clips/                                   # every clip in the folder
python3 make_short.py "https://youtu.be/XXXX" --title "NO WAY" # download + make short
```

### Default style (grumpy)

Every short is now edited like this automatically (`--style grumpy`, the default):

- **Gradient title** (Anton, blue → purple → pink → orange) on the blurred band at the top. Emoji are left out of titles.
- **Big 4:5 gameplay window** in the middle with blurred gameplay behind it
- **Word-by-word voice captions**: short chunks in white, the word being said in yellow. `--no-captions` turns them off; misheard outro phrases like "thanks for watching" are dropped
- **Handle bar** with Twitch, TikTok, Instagram and YouTube icons and `@GRUMPYCHEES_` (`--handle "@name"` to change it, `--handle ""` to hide it)
- **Hook first** (opens on the payoff, `--hook TIME` to choose it, `--no-hook` to skip)
- **No camera shake / zoom pulses**

```bash
python3 twitch_clips.py https://www.twitch.tv/videos/2952374073 --at 15:15-15:27,16:33-17:12 --title "bro really jumped off the bridge" --hook 16:47.4
```

AI upscaling (sharper gameplay, Real-ESRGAN): add `--ai-enhance`. It's slow without a graphics card (about 1.5 hours per minute of video), so use it on the shorts you plan to post.

Older looks are still there with `--style blur` or `--style crop` (plus `--viral`).

### Viral edit (`--viral`)

```bash
python3 make_short.py Clips/myclip.mp4 --viral --title "bro thought he got away 😭💀"
```

Copies the editing patterns common in popular GTA 6 / gaming shorts:
- **Hook first** – opens on the biggest moment, then a white flash cuts back to the build-up
- **No camera shake or zoom pulses** by default. Add `--punch-in` if you ever want zooms on loud hits (gunshots, crashes, explosions)
- **Meme caption** in a white box with real emoji
- **Punchier color** and sharpening
- **Progress bar** along the bottom

3. The result lands in `Finished/<name>_short.mp4`

Videos in `Clips/` and `Finished/` are git-ignored, so they're only pushed when you ask.

Only use clips you own or have permission to repost — reuploading other creators'
footage can get your account copyright strikes.

## Twitch clips

```bash
python3 twitch_clips.py YOUR_CHANNEL                      # top 5 clips, last 7 days
python3 twitch_clips.py YOUR_CHANNEL --range 24h --viral  # last 24h, viral edit
python3 twitch_clips.py YOUR_CHANNEL --list               # just list them
python3 twitch_clips.py https://clips.twitch.tv/Slug      # one specific clip
```

Picks your most-viewed clips, downloads them to `Clips/twitch/`, and makes a short
from each in `Finished/`. Clips already done are skipped.

No clips? Pull highlights straight from your past broadcasts. It grabs only the
audio first to find the loudest moments, then downloads just those parts in HD:

```bash
python3 twitch_clips.py YOUR_CHANNEL --streams 3 --viral               # 3 highlights from each of last 3 streams
python3 twitch_clips.py YOUR_CHANNEL --streams 1 --per-stream 5 --length 45
python3 twitch_clips.py https://www.twitch.tv/videos/123456789 --viral  # one broadcast
```

Cut an exact moment from a broadcast and open the short on its payoff:

```bash
python3 twitch_clips.py https://www.twitch.tv/videos/2949052807 --at 33:17-33:56 --hook 33:29.5 --viral --title "the highway said NO 💀"
```

More options for `--at` montages:

```bash
# 2nd part at 2x speed, no jump-ahead opening, heavy outlined caption (no white box)
python3 twitch_clips.py https://www.twitch.tv/videos/2949263511 \
  --at 21:13.5-21:35,3:02-3:39x2 --no-hook --viral --caption-style outline \
  --title "crouch money glitch in GTA 6"
```

### Voice captions

```bash
# automatic captions of what you say (first run downloads a speech model, ~1.5 GB)
python3 twitch_clips.py https://www.twitch.tv/videos/123 --at 4:31-4:47 --viral --voice-captions
# fix a misheard phrase
python3 twitch_clips.py ... --voice-captions --fix "right air=right there"
# or hand-edit captions in a JSON file: [["text", start, end], ...]
python3 twitch_clips.py ... --subs captions/crouch_money_glitch.json
```

Swear words are softened (f*ck) automatically. Needs `pip install faster-whisper`.

### Title font and color

`--title-font` picks the title font: a `.ttf` path, or a name from `fonts/` (Anton, LuckiestGuy, Bangers, all free Google Fonts).
`--title-color` sets the title color, e.g. `yellow` or `"#FFD600"`.

```bash
python3 twitch_clips.py https://www.twitch.tv/videos/2949263511 --at 2:37-2:42,2:49-3:02,3:02-3:39x2,4:31-4:47 --no-hook --viral --caption-style outline --title "crouch money glitch in GTA 6" --title-font LuckiestGuy --title-color "#FFD600"
```

## Finding the best driving: drifts, jumps, rally runs

```bash
python3 driving_finder.py https://www.twitch.tv/videos/2959045255 --top 12 --sheet
python3 driving_finder.py https://www.twitch.tv/videos/2959045255 --compile 60 --title "BEST DRIFTS, TURNS AND JUMPS"
```

Scores every quarter second of a broadcast for drifts, jumps, hairpins and clean rally driving, and skips crashes, menus, maps, on-foot scenes and nudity.
It uses a vision model (CLIP) on each frame, optical flow for how hard the camera swings through a turn, and audio for impact thumps.
Two small classifiers on top, "highlight?" and "crash?", are trained on hand-checked moments in `driving_labels.json`.
The trained weights are in `driving_head.json`.

- `--sheet` saves a contact sheet of the picks in `Clips/analysis/` for a quick look.
- `--compile 60` renders the picks as a 1-minute short with `twitch_clips.py`.
- `--kind drift` shows one kind only.
- `--from 15:00 --to 40:00` limits the search to part of the stream.
- `--strict 0.5` is stricter about crashes (the default is 0.65). Big dusty drifts can look like crashes, so a lower setting also drops some good drifts.

The first run analyses the stream at low resolution, about 1 minute per 5 minutes of video, and caches the result.
To teach it, add checked times to `driving_labels.json` (`highlight`, `clean`, `crash`, `skip`) and run `python3 driving_finder.py --train`.
It prints how well it catches crashes on streams it wasn't trained on.
It's trained on about 3 minutes of crashes so far, so check the contact sheet before posting.

## Twitch chat: who said what

```bash
python3 twitch_chat.py grumpychees_
```

Prints every chat message from your last 5 broadcasts: time in the stream, date/time (UTC), username and message.
Use `--streams 10` for more broadcasts, a `https://www.twitch.tv/videos/<id>` link for one broadcast, and `--save` to also write `Chat/<id>.txt` (kept off GitHub).
Accounts Twitch has since banned or deleted, usually spam bots, show as "(deleted/banned account)".
- `drift_judge.py` — finds and ranks the best drifts like a drift judge (angle, how long it is held, speed, smoothness, transitions) and drops crashes and spins. Teach it with `drift_labels.json`, then `python3 drift_judge.py --train`.
