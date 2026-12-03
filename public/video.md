---
name: video
description: Produce launch videos, product demos, UI explainers, trailers, motion graphics, and social reels using /v1/frame, Hanzo Creative Suite models (koma, iro, koe, uta, oto, mori), Studio pipelines (/v1/studio/runs), and canonical OS/MCP tools (browser, computer, ui, exec, fs, hanzo, post).
---

# Video

Produce polished, ship-ready video across every format — product launches, live UI demos, technical explainers, trailers, motion graphics, and vertical/square social reels — on one orthogonal stack.

## Stack (One Tool Per Concern)

### 1. Layered Graphic Frames & Keyframes — `POST /v1/frame`

Never let a diffusion model render typography. Use `frame` on `https://api.hanzo.ai/v1` for crisp title cards, hero plates, terminal diffs, chapter slates, end cards, and thumbnails:

- **`POST /v1/frame`** (alias for `POST /v1/frame/generations`): Strips text triggers from `prompt` so `iro` (default; also `qwen-image`, `z-image-turbo`, `flux-3`) renders a strictly text-free background, auto-detects dark hardware/terminal surfaces, and composites pixel-perfect `@hanzo/font` (`Zen` + `Zen Mono`) typography, pills, and HTML/UI/terminal layers on top.
  - Layouts: `split-left` (default), `split-right`, `center`, `bottom-left`.
  - Themes: `light` (default), `glass`, `dark`.
  - Key fields: `prompt`, `model`, `size` (e.g. `1344x768`, `1024x1024`), `eyebrow`, `headline`, `accent`, `subhead`, `pills`, `terminal` (`header`, `title`, `command`, `file`, `diff`, `status`, `badge`), `copy_box`, `terminal_box`, `layers`.
  - Returns `data[0].b64_json` (rendered frame), `data[0].background_b64` (clean background), `data[0].html`, and `data[0].layers`.
- **`POST /v1/frame/edits`**: Re-composites typography, layout, theme, or custom `layer_patches` over an existing `background_b64` in ~15ms with zero diffusion cost. Pass `instruction` (natural-language edit) or explicit `layers`/`layer_patches`. Set `edit_background: true` to regenerate only the visual backdrop while preserving every text/UI layer.

```bash
curl -sS https://api.hanzo.ai/v1/frame/generations \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "iro",
    "size": "1344x768",
    "theme": "dark",
    "layout": "split-left",
    "eyebrow": "LAUNCH",
    "headline": "Ship in one command.",
    "subhead": "Zero-config inference, storage, and deploy.",
    "pills": ["api.hanzo.ai/v1", "19 MCP tools"],
    "prompt": "Minimal obsidian monolith on matte black studio cyclorama, razor rim light"
  }' | jq -r '.data[0].b64_json' | base64 -d > work/title-card.png
```

```bash
# Iterate copy or layout in ~15ms with zero diffusion cost
curl -sS https://api.hanzo.ai/v1/frame/edits \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "background_b64": "'"$(cat work/bg.b64)"'",
    "theme": "glass",
    "layout": "center",
    "headline": "Built for speed.",
    "instruction": "Switch to glass theme and center the headline"
  }'
```

### 2. Creative Suite Models (`https://api.hanzo.ai/v1`)

Discover active models via `GET https://api.hanzo.ai/v1/models`. Authenticate with `HANZO_API_KEY` from KMS (never hardcode keys on disk).

| Modality | Canonical Model | Aliases | Endpoint | Purpose |
|---|---|---|---|---|
| **Video** | `koma` | `zen-video` | `POST /v1/videos/generations` → `GET /v1/videos/{id}` → `GET /v1/videos/{id}/content` | Async text/image-to-video B-roll, cinematic openers, product motion |
| **Image** | `iro` | `zen-image`, `zen3-image` | `POST /v1/images/generations`, `POST /v1/frame/generations` | Stills, keyframes, clean backdrops, thumbnails |
| **Voice** | `koe` | `zen-voice`, `zen-voice-mini` | `POST /v1/audio/voice` (native) or `POST /v1/audio/speech` (OpenAI-compatible) | Narration, voiceover (opt-in only) |
| **Music** | `uta` | `zen-music`, `zen-musician` | `POST /v1/audio/music` | Original soundtrack beds matched to mood and tempo |
| **SFX / Foley** | `oto` | `zen-foley` | `POST /v1/audio/foley` | Motion-matched UI clicks, swells, impacts, transitions |
| **3D** | `mori` | `zen-3d` | `POST /v1/3d/generations` | 3D product models, turntables, hardware hero assets |

#### Async Video Generation (`koma`)

```bash
JOB_ID=$(curl -sS https://api.hanzo.ai/v1/videos/generations \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "koma",
    "prompt": "Slow macro push-in across matte obsidian hardware chassis, subtle specular edge highlight, 24fps cinema lens",
    "size": "1280x720",
    "seconds": 5
  }' | jq -r '.id')

# Poll GET /v1/videos/{id} until status == "completed", then download:
curl -sS -L "https://api.hanzo.ai/v1/videos/${JOB_ID}/content" \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -o work/broll-koma.mp4
```

#### Audio Generation (`uta`, `oto`, `koe`)

```bash
# Music bed (uta)
curl -sS https://api.hanzo.ai/v1/audio/music \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"uta","prompt":"Minimal driving synth pulse, crisp hi-hats, clean modern product launch bed, 118 BPM, 22 seconds"}' \
  -o work/music.mp3

# Foley / UI accent (oto)
curl -sS https://api.hanzo.ai/v1/audio/foley \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"oto","prompt":"Crisp mechanical tactile switch click with subtle low-end thud"}' \
  -o work/sfx-click.wav

# Voiceover — only when requested (koe)
curl -sS https://api.hanzo.ai/v1/audio/voice \
  -H "Authorization: Bearer ${HANZO_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"koe","input":"One API. Every model. Ship today."}' \
  -o work/voiceover.wav
```

#### Cloud Studio Pipelines (HIP-0506)

For durable multi-step cloud rendering, reusable brand tokens, or GPU worker fan-out, use Studio (`https://api.hanzo.ai/v1/studio`):

- `GET /v1/studio/brands` — Load W3C design tokens (color, font, type, space, radius, logos).
- `POST /v1/studio/estimate` — Price a graph before starting.
- `POST /v1/studio/runs` — Execute durable graphs with ops `render.composition`, `video.generate`, `video.edit`, `music.generate`, `studio.render`, `render.html`, `render.slides`, and `model.generate`.
- `GET /v1/studio/runs/{id}/events` — Stream Server-Sent Events progress.

### 3. OS & Canonical MCP Tools

| Tool | Role in Video Production |
|---|---|
| `browser` | Capture live web apps via CDP at exact target viewports (`1920x1080`, `1080x1920`, `1080x1080`), dismiss overlays, trigger scroll reveals, record real interactive flows, and drive deterministic HTML/CSS frame rendering. |
| `computer` | Capture native desktop apps, macOS/Windows/Linux windows, and live terminal sessions when browser capture cannot reach the surface. |
| `ui` | Pull verified `@hanzo/ui` and `@hanzo/gui` design tokens, typography (`Zen`, `Zen Mono`), and monochrome surface palettes so motion graphics match the product. |
| `exec` | Run `ffmpeg` / `ffprobe` encoding, loudness normalization, audio mixing, frame extraction, deterministic Chromium capture scripts, or programmatic renderers (`npx hyperframes`, `npx remotion`). |
| `fs` | Stage assets under `<output-dir>/work/`, manage storyboards, clean intermediates. |
| `hanzo` | Store masters in S3 (`service: "s3"`), fetch credentials via KMS (`service: "kms"`), dispatch Studio runs, and publish via `post` (`service: "social"`). |
| `post` | Schedule and publish finished videos and thumbnails across connected social channels (`https://post.hanzo.ai`, `@hanzo/post`, or MCP tool `hanzo` with `service: "social"`). |

## Production Workflow

### Step 1: Storyboard & Contract

Define before generating a single frame:
1. **Goal & duration**: Target length (e.g., 15–25s launch video, 30–60s explainer, 10–15s social clip).
2. **Aspect ratio(s)**:
   - Landscape (`16:9`): `1920x1080` at `30fps` (or `60fps` for fast UI motion)
   - Vertical (`9:16`): `1080x1920` at `30fps` (Reels, Shorts, TikTok)
   - Square (`1:1`): `1080x1080` at `30fps` (feeds, embeds)
3. **Scene table**: Beat-by-beat list with timestamp, visual source (`browser` capture, `frame` plate, `koma` clip, `computer` recording, or HTML/CSS motion scene), verbatim copy, motion move, and audio cue.
4. **Reading-time floor**: Keep pace crisp with fast entrances (0.25–0.5s) and tight cuts, **never** by cutting text before a viewer can read it:
   - Short label (1–3 words): ≥0.8s settled.
   - Headline or sentence: ~0.3s per word, minimum 1.2s settled.
5. **Grounding & redaction**: Every name, number, feature, or quote shown on screen must come from real source files, live app state, or verified metrics. Never leak secrets, tokens, internal hostnames, or real customer PII into captures or overlays.

### Step 2: Capture & Generate Visuals

Choose the sharpest source for each beat — never settle for flat static panning when real motion is possible:

1. **Real Product UI (`browser` / `computer`)**: Capture the product *in use* (`entry → key action → result`) at 2× pixel density or exact target resolution. Strip cookie banners/popups first; scroll section-by-section so lazy animations render.
2. **Typographic & Terminal Plates (`POST /v1/frame`)**: Generate hero title slates, terminal diff showcases, and end cards with crisp `@hanzo/font` typography. Iterate copy or layout via `POST /v1/frame/edits` without regenerating backgrounds.
3. **Deterministic HTML/CSS Motion (Chromium + `ffmpeg` or Hyperframes/Remotion)**: Compose real captured screenshots, SVG marks, and product typography inside a deterministic timeline driven by `window.__setTime(t)` (advancing frame-by-frame at `t = frame / fps` with zero dropped frames or real-time jitter).
4. **Generative Inserts (`koma`, `iro`, `mori`)**: Use `koma` for 3–5s cinematic B-roll or product atmosphere, `iro` for bespoke artwork, and `mori` for 3D turntable hero shots.

### Step 3: Audio & Mix

- **Music (`uta`)**: Bed level `0.25–0.40` (lower `0.12–0.20` for deadpan/minimal tones; duck to `0.12–0.15` underneath narration). Fade cleanly in (0.2s) and out (0.8–1.2s) at the end.
- **SFX (`oto`)**: Align to the **start** of visual motion (`0.0–0.1s` lead), never the end. Keep restrained (3–6 well-placed cues in a 20s cut).
- **Voiceover (`koe`)**: Opt-in only. Fit the script inside the target duration; never bloat runtime just to fit verbose narration.
- **Master mix**: Normalize stereo audio to `-14 LUFS`, true peak `-1.0 dBTP`, `48 kHz`, AAC `192k`.

```bash
ffmpeg -y \
  -i work/video-silent.mp4 \
  -i work/music.mp3 \
  -i work/sfx-hit.wav \
  -filter_complex "\
    [1:a]atrim=0:20,volume=0.32,afade=t=in:st=0:d=0.25,afade=t=out:st=18.8:d=1.2[bed]; \
    [2:a]adelay=3200|3200,volume=0.70[hit]; \
    [bed][hit]amix=inputs=2:duration=first:dropout_transition=0,loudnorm=I=-14:TP=-1.0:LRA=11[aout]" \
  -map 0:v -map "[aout]" \
  -c:v copy -c:a aac -b:a 192k -ar 48000 \
  -movflags +faststart work/master.mp4
```

### Step 4: Encode Multi-Aspect Renders & Bake Frame-0 Poster

Always encode universal H.264 playback compatibility (`yuv420p`, `+faststart`):

```bash
# Final master encode (example from PNG frame sequence at 30fps)
ffmpeg -y -framerate 30 -i work/frames/frame_%05d.png \
  -i work/audio-mix.wav \
  -c:v libx264 -crf 18 -preset slow -pix_fmt yuv420p \
  -c:a aac -b:a 192k -ar 48000 \
  -shortest -movflags +faststart output/video.mp4
```

**Bake the strongest settled frame as frame 0** (Slack, X/Twitter, Discord, and LinkedIn ignore embedded cover metadata and grab frame 0 as the idle thumbnail):

```bash
# 1. Extract the strongest settled beat (e.g., at 3.2s) as poster
ffmpeg -y -ss 3.2 -i output/video.mp4 -frames:v 1 -q:v 2 output/poster.jpg

# 2. Replace only frame 0 pixels with poster.jpg (duration, frame count, and audio unchanged)
ffmpeg -y -i output/video.mp4 -i output/poster.jpg \
  -filter_complex "[0:v][1:v]overlay=0:0:enable='eq(n,0)'[v]" \
  -map "[v]" -map "0:a?" \
  -c:v libx264 -crf 18 -preset slow -pix_fmt yuv420p \
  -c:a copy -movflags +faststart output/video.poster.mp4 \
  && mv output/video.poster.mp4 output/video.mp4
```

### Step 5: Visual Frame QA (Mandatory Before Shipping)

Never ship a blind render. Extract 4 keyframes spanning hook, core UI/flow, highlight, and outro, verify stream metadata with `ffprobe`, and visually inspect every keyframe:

```bash
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height,r_frame_rate,pix_fmt -of json output/video.mp4

for pair in "1:1.5" "2:6.0" "3:12.0" "4:18.0"; do
  idx="${pair%%:*}"; ts="${pair##*:}"
  ffmpeg -y -ss "$ts" -i output/video.mp4 -frames:v 1 "output/qa-frame-${idx}.png"
done
```

Check every frame for:
- Text contrast (WCAG AA minimum), zero clipping/overflow, and safe margins on `9:16` / `1:1`.
- Zero garbled text, broken images, blank transitions, or stale placeholders.
- Factual accuracy against the source repo or live product.
- Clean audio levels (no clipping, no abrupt cutoffs).

### Step 6: Deliver & Publish

- Save deliverables locally (`video.mp4`, `poster.jpg`, QA frames, and storyboard).
- Upload to cloud storage (`hanzo` with `service: "s3"`) or publish across social channels via **`post`** (`https://post.hanzo.ai`, `@hanzo/post`, or canonical MCP tool `hanzo` with `service: "social"`) **only when explicitly confirmed by the user**.

## Composable Skills

- **`brag`** (`/skills/brag/SKILL.md`): Turns shipped code, PRs, live URLs, and metrics into a 15–25s launch video + share copy, delegating rendering to this `video` skill.
- **`post`** (`https://post.hanzo.ai`, `@hanzo/post`): Multi-channel scheduling and publishing for rendered videos and thumbnails.
- **`ui`** (`/skills/ui/SKILL.md`): `@hanzo/ui` and `@hanzo/gui` design tokens and visual parity rules.
