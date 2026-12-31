# va-perception

[한국어](README.ko.md)

An agent skill that lets Claude Code and Codex **watch and listen** to video and audio: local files or YouTube / TikTok / Instagram / X URLs.

Its main job is **sound**. Coding agents read images well, so they judge the picture themselves from extracted frames, and the skill supplies what they can't hear: speech, tone of voice, music and sound effects. It runs five passes and leaves a single `report.md` plus timestamped contact sheets the agent opens as images.

| Pass | Engine | Output |
|---|---|---|
| Structure | ffmpeg (`scdet`, `blackdetect`, `silencedetect`, `ebur128`) | cuts, shot count, average shot length, black frames, silence, LUFS |
| Eyes | ffmpeg + Pillow | frames right after each cut plus even coverage, tiled 4×3 with timestamps burned in |
| Speech | ElevenLabs Scribe v2 (direct or Vercel AI Gateway) · whisper.cpp (offline) | utterances with timestamps, speaker ids, audio events |
| Watcher | Gemini 3.8 Flash (direct or AI Gateway), falls back to 3.6 Flash | tone of voice, music and sound effects, a scene-by-scene timeline to compare with the frames, timestamped answer to your question |
| Music | librosa, optional demucs | BPM, beats, key + Camelot, sections, energy peaks, drop candidates, vocal activity |

It started as a rework of [claude-video-vision](https://github.com/jordanrendric/claude-video-vision). Instead of an MCP server it ships as a plain skill with two self-contained `uv` scripts, so the same folder works in Claude Code, the Codex CLI and the desktop apps that read those skill directories.

## Do you still need it?

Less and less, as models learn to take video and audio directly. In a small check in December 2026, Codex 0.180.0 with GPT-6.3 Astra watched and listened to a clip by itself, while Claude Code could see frames but not hear. If your agent can already hear, use this only for measurements such as cut times, loudness, BPM and key.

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

The skill runs without any key: ffmpeg structure, frames, whisper.cpp transcripts and music analysis all stay local. Keys add Gemini's watch pass and ElevenLabs transcripts.

### 1. Where keys live

```
~/.config/va-perception/.env      # created by `vap.py setup` / install.sh, chmod 600
```

Keep keys there and nowhere else:

- **Not in the skill folder or this repo.** `.gitignore` blocks `.env`, `.env.*` and credential files, but a key file outside the repo survives `git pull`, reinstalls and forks.
- **Not only in your shell profile.** Desktop apps (Claude, Codex) often start without sourcing `~/.zshrc`, so exported variables may be missing there. The file is read in every case.
- Process environment variables override the file. That's handy for CI or a one-off `GEMINI_API_KEY=... vap.py ...`.
- To use another file, set `VAP_ENV_FILE=/path/to/file`.

### 2. Pick one option

| | Variables | Get a key | Used for |
|---|---|---|---|
| A. Provider keys | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | [Google AI Studio](https://aistudio.google.com/apikey) | Gemini 3.8 Flash watch pass |
| | `ELEVENLABS_API_KEY` | [ElevenLabs → API keys](https://elevenlabs.io/app/settings/api-keys). A restricted key needs only *Speech to Text* | Scribe v2 transcripts with speakers and audio events |
| B. One gateway key | `AI_GATEWAY_API_KEY` | Vercel dashboard → AI Gateway → API Keys | `google/gemini-3.8-flash` and `elevenlabs/scribe-v2` |

You can mix them, for example Gemini direct and speech through the gateway. Direct keys win. `VAP_PROVIDER=gateway` forces the gateway.

### 3. Fill and check

```bash
$EDITOR ~/.config/va-perception/.env
uv run --script skills/va-perception/scripts/vap.py setup
# key  GEMINI_API_KEY      set
# route vision → direct · stt → elevenlabs
```

`setup` reports only whether a key is set, never its value. It also warns if the file is readable by other users. The full commented template is [`.env.example`](.env.example).

### Offline speech-to-text

```bash
brew install whisper-cpp
uv run --script skills/va-perception/scripts/vap.py setup --whisper-model large-v3-turbo-q5_0   # ~550 MB, once
```

It is used automatically when no speech key is set. `VAP_STT_BACKEND=whisper` forces it, so audio never leaves your machine.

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
