#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["librosa>=0.10.2", "numpy>=1.26", "soundfile>=0.12"]
# ///
"""Music analysis for va-perception: tempo, beats, key, sections, energy.

    uv run --script music.py <media> [--out music.json] [--stems]

--stems runs demucs (htdemucs, two stems) first so tempo/key are measured on
the accompaniment and vocal activity can be reported. demucs runs in its own
throw-away uv environment because it pins an older torch.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np

SR = 22050
KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles.
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CAMELOT_MAJOR = {
    "B": "1B",
    "F#": "2B",
    "C#": "3B",
    "G#": "4B",
    "D#": "5B",
    "A#": "6B",
    "F": "7B",
    "C": "8B",
    "G": "9B",
    "D": "10B",
    "A": "11B",
    "E": "12B",
}
CAMELOT_MINOR = {
    "G#": "1A",
    "D#": "2A",
    "A#": "3A",
    "F": "4A",
    "C": "5A",
    "G": "6A",
    "D": "7A",
    "A": "8A",
    "E": "9A",
    "B": "10A",
    "F#": "11A",
    "C#": "12A",
}

# demucs 4.0.1 breaks with torchaudio >= 2.9 (save needs torchcodec), so pin a known-good pair.
DEMUCS_CMD = [
    "uv",
    "run",
    "--quiet",
    "--isolated",
    "--no-project",
    "--python",
    "3.11",
    "--with",
    "demucs==4.0.1",
    "--with",
    "torch==2.5.1",
    "--with",
    "torchaudio==2.5.1",
    "--with",
    "numpy<2",
    "--with",
    "soundfile",
    "python",
    "-m",
    "demucs",
]


def log(msg: str) -> None:
    print(f"[music] {msg}", file=sys.stderr, flush=True)


def to_wav(src: Path, dest: Path, sr: int = SR, mono: bool = True) -> Path:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-vn", "-ar", str(sr)]
    cmd += ["-ac", "1"] if mono else ["-ac", "2"]
    subprocess.run(cmd + [str(dest)], check=True)
    return dest


def estimate_key(y: np.ndarray) -> tuple[str, str, float]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR).mean(axis=1)
    scores = []
    for i in range(12):
        scores.append((np.corrcoef(chroma, np.roll(MAJOR, i))[0, 1], KEYS[i], "major"))
        scores.append((np.corrcoef(chroma, np.roll(MINOR, i))[0, 1], KEYS[i], "minor"))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    name = f"{best[1]} {best[2]}"
    camelot = (CAMELOT_MAJOR if best[2] == "major" else CAMELOT_MINOR)[best[1]]
    # Margin over the runner-up is a usable confidence signal; < 0.05 means ambiguous.
    return name, camelot, round(float(best[0] - second[0]), 3)


def sections(y: np.ndarray, duration: float) -> list[dict]:
    if duration < 8:
        return [{"start": 0.0, "end": round(duration, 2)}]
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, hop_length=hop, n_mfcc=13)
    feats = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mfcc, axis=1)])
    feats = librosa.util.sync(feats, librosa.util.fix_frames(np.arange(0, feats.shape[1], 43)), aggregate=np.median)
    k = int(min(10, max(2, round(duration / 15))))
    k = min(k, feats.shape[1] - 1)
    bounds = librosa.segment.agglomerative(feats, k)
    times = sorted(set([0.0] + [round(float(b) * 43 * hop / SR, 2) for b in bounds] + [round(duration, 2)]))
    return [{"start": a, "end": b} for a, b in zip(times, times[1:], strict=False) if b - a >= 1.0]


def energy(y: np.ndarray, duration: float) -> tuple[list[float], list[float], list[float]]:
    hop = int(SR * 0.5)
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=hop)
    db = librosa.amplitude_to_db(rms, ref=np.max)
    n_peaks = int(min(8, max(3, duration // 10)))
    peak_idx = np.argsort(db)[::-1]
    peaks: list[float] = []
    for i in peak_idx:
        if all(abs(t[i] - p) > 3 for p in peaks):
            peaks.append(round(float(t[i]), 1))
        if len(peaks) >= n_peaks:
            break
    jumps = np.diff(db)
    drops: list[float] = []
    for i in np.argsort(jumps)[::-1]:
        if jumps[i] < 6:
            break
        if all(abs(t[i + 1] - d) > 3 for d in drops):
            drops.append(round(float(t[i + 1]), 1))
        if len(drops) >= 5:
            break
    curve = [round(float(x), 1) for x in db]
    return sorted(peaks), sorted(drops), curve


def vocal_activity(vocals: np.ndarray) -> list[dict]:
    hop = int(SR * 0.25)
    rms = librosa.feature.rms(y=vocals, frame_length=hop * 2, hop_length=hop)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    active = db > -30
    t = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=hop)
    spans: list[dict] = []
    start = None
    for i, on in enumerate(active):
        if on and start is None:
            start = t[i]
        if (not on or i == len(active) - 1) and start is not None:
            end = t[i]
            if spans and start - spans[-1]["end"] < 0.6:
                spans[-1]["end"] = round(float(end), 2)
            elif end - start >= 0.4:
                spans.append({"start": round(float(start), 2), "end": round(float(end), 2)})
            start = None
    return spans


def separate(src: Path, workdir: Path) -> tuple[Path, Path]:
    stereo = to_wav(src, workdir / "for_demucs.wav", sr=44100, mono=False)
    log("demucs htdemucs two-stem separation (first run installs torch, can take minutes)")
    subprocess.run(
        DEMUCS_CMD + ["--two-stems", "vocals", "-n", "htdemucs", "-o", str(workdir / "stems"), str(stereo)], check=True
    )
    base = workdir / "stems" / "htdemucs" / stereo.stem
    return base / "vocals.wav", base / "no_vocals.wav"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", help="write JSON here (default: stdout)")
    ap.add_argument("--stems", action="store_true", help="separate vocals/accompaniment with demucs first")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found")
    src = Path(args.src).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve().parent if args.out else Path(tempfile.mkdtemp())
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"source": str(src)}
    mix = to_wav(src, out_dir / "music_mix.wav")
    target = mix
    vocals_path = None
    if args.stems:
        vocals_path, accomp = separate(src, out_dir)
        target = accomp
        result["analysed_on"] = "accompaniment (demucs)"
        result["stems"] = {"vocals": str(vocals_path), "accompaniment": str(accomp)}

    y, _ = librosa.load(str(target), sr=SR, mono=True)
    duration = len(y) / SR
    result["duration"] = round(duration, 2)
    log("tempo / beats")
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=SR)
    beats = librosa.frames_to_time(beat_frames, sr=SR)
    result["tempo_bpm"] = round(float(np.atleast_1d(tempo)[0]), 1)
    result["beats"] = [round(float(b), 3) for b in beats]
    if len(beats) > 4:
        ibi = np.diff(beats)
        result["tempo_stability"] = round(float(1 - np.std(ibi) / np.mean(ibi)), 3)
    onsets = librosa.onset.onset_detect(y=y, sr=SR, units="time")
    result["onset_count"] = int(len(onsets))
    result["onsets_per_sec"] = round(len(onsets) / max(duration, 0.1), 2)
    log("key")
    result["key"], result["camelot"], result["key_confidence"] = estimate_key(y)
    log("sections / energy")
    result["sections"] = sections(y, duration)
    result["energy_peaks"], result["drops"], result["energy_db_per_0_5s"] = energy(y, duration)
    result["brightness_hz"] = round(float(librosa.feature.spectral_centroid(y=y, sr=SR).mean()), 0)
    if vocals_path:
        v, _ = librosa.load(str(vocals_path), sr=SR, mono=True)
        result["vocal_activity"] = vocal_activity(v)

    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        log(f"saved {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
