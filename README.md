# va-perception

An agent skill that lets Claude Code and Codex **watch and listen** to video and audio: local files or YouTube / TikTok / Instagram / X URLs.

The agent can't play media, so the skill runs five passes and leaves a single `report.md` plus timestamped contact sheets the agent opens as images.

| Pass | Engine | Output |
|---|---|---|
| Structure | ffmpeg (`scdet`, `blackdetect`, `silencedetect`, `ebur128`) | cuts, shot count, average shot length, black frames, silence, LUFS |
| Eyes | ffmpeg + Pillow | frames right after each cut plus even coverage, tiled 4×3 with timestamps burned in |
| Speech | ElevenLabs Scribe v3 (direct) · Scribe v2 (Vercel AI Gateway) · whisper.cpp (offline) | utterances with timestamps, speaker ids, audio events |
| Watcher | Gemini 3.8 Flash (direct or AI Gateway), falls back to 3.6 Flash | scene-by-scene timeline, verbatim on-screen text, audio description, timestamped answer to your question |
| Music | librosa, optional demucs | BPM, beats, key + Camelot, sections, energy peaks, drop candidates, vocal activity |

It started as a rework of [claude-video-vision](https://github.com/jordanrendric/claude-video-vision). Instead of an MCP server it ships as a plain skill with two self-contained `uv` scripts, so the same folder works in Claude Code, the Codex CLI and the desktop apps that read those skill directories.

## Install

Requirements: [uv](https://docs.astral.sh/uv/) and ffmpeg. yt-dlp is needed for URLs, and whisper.cpp for offline speech-to-text.

```bash
brew install uv ffmpeg yt-dlp whisper-cpp   # macOS
git clone https://github.com/shalomeir/va-perception.git
cd va-perception && ./install.sh
```

`install.sh` symlinks `skills/va-perception` into `~/.claude/skills/` and `~/.codex/skills/`, then runs `setup`. That creates `~/.config/va-perception/.env` (chmod 600) and lists which dependencies and keys it finds.

As a Claude Code plugin instead:

```
/plugin marketplace add shalomeir/va-perception
/plugin install va-perception
```

## Keys

Put keys in **`~/.config/va-perception/.env`**, not in the skill folder. That way a `git pull` or a reinstall never touches them, a public fork can't leak them, and GUI apps that don't load your shell profile still find them. Process environment variables override the file. `VAP_ENV_FILE` points to a different file.

Pick one option, or mix them:

```bash
# A: provider keys
GEMINI_API_KEY=...        # GOOGLE_API_KEY also works
ELEVENLABS_API_KEY=...

# B: one Vercel AI Gateway key for both
AI_GATEWAY_API_KEY=...
```

Routing: direct keys win over the gateway. `VAP_PROVIDER=gateway` forces the gateway. `VAP_STT_BACKEND=whisper` keeps audio on your machine. All overrides are listed in [`.env.example`](.env.example).

For offline speech-to-text, download a whisper.cpp model once:

```bash
uv run --script skills/va-perception/scripts/vap.py setup --whisper-model large-v3-turbo-q5_0
```

## Use

Just mention a file or URL to the agent ("what does this ad claim? ~/Downloads/ad.mp4"). The skill triggers by itself. You can also run it directly:

```bash
S=skills/va-perception/scripts
uv run --script $S/vap.py watch ad.mp4 -q "What product is shown and what does it claim?"
uv run --script $S/vap.py watch https://youtube.com/shorts/... --music --stems
uv run --script $S/vap.py frames ad.mp4 --at 12.4,13.0 --width 1280
uv run --script $S/vap.py transcribe ad.mp4 --keyterm "Illiyoon" --language ko
uv run --script $S/vap.py gemini ad.mp4 --start 0:20 --end 0:40 -q "Read every caption"
uv run --script $S/music.py track.mp3 --stems
```

Results are cached in `~/.cache/va-perception/<name>-<hash>/`: `report.md`, `analysis.json`, `transcript.{json,md}`, `gemini.{json,md}`, `music.json`, `frames/`, and `frames/sheets/`.

## Cost and limits

- Gemini: a 1-minute clip is about 15–20k input tokens, roughly $0.01–0.02 on 3.8 Flash. Every report prints its own estimate.
- ElevenLabs Scribe bills per audio minute. whisper.cpp is free.
- whisper.cpp can hallucinate over music or silence (`*Piano music*`, repeated phrases) and has no speaker ids.
- Gemini can misread small captions. Check them against frames at `--width 1280`.
- The first `--stems` run installs torch into a throwaway uv environment (one-time, about 1 GB). After that, a 1-minute clip separates in well under a minute on Apple Silicon.

## License

MIT
