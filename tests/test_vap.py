"""Unit tests for the pure parts of vap.py.

uv run --with pytest --with httpx --with pillow pytest -q tests
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "va-perception" / "scripts" / "vap.py"
spec = importlib.util.spec_from_file_location("vap", SCRIPT)
vap = importlib.util.module_from_spec(spec)
sys.modules["vap"] = vap
spec.loader.exec_module(vap)


def test_parse_time_and_format_round_trip():
    assert vap.parse_time("1:03.5") == pytest.approx(63.5)
    assert vap.parse_time("12") == 12
    assert vap.parse_time(None) is None
    assert vap.ts(63.5) == "01:03.5"
    assert vap.ts(3725) == "1:02:05.0"


def test_words_group_by_speaker_and_pause():
    words = [
        {"text": "Hi", "start": 0.0, "end": 0.3, "type": "word", "speaker_id": "s0"},
        {"text": " ", "type": "spacing"},
        {"text": "there.", "start": 0.35, "end": 0.7, "type": "word", "speaker_id": "s0"},
        {"text": "Yo", "start": 0.8, "end": 1.0, "type": "word", "speaker_id": "s1"},
        {"text": "(laughs)", "start": 3.0, "end": 3.5, "type": "audio_event", "speaker_id": "s1"},
    ]
    segs = vap.words_to_segments(words, offset=10)
    assert [s["text"] for s in segs] == ["Hi there.", "Yo", "(laughs)"]
    assert segs[0]["start"] == 10.0 and segs[0]["speaker"] == "s0"
    assert segs[2]["events"] == ["(laughs)"]


def test_pick_times_keeps_cuts_and_cap():
    times = vap.pick_times(60, 0, 60, max_frames=12, scenes=[10.0, 30.0])
    assert len(times) <= 12
    assert any(abs(t - 10.25) < 0.01 for t in times)
    assert times == sorted(times)
    assert all(b - a >= 0.4 for a, b in zip(times, times[1:], strict=False))


def test_env_file_does_not_override_process_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file\nELEVENLABS_API_KEY='quoted'\n# AI_GATEWAY_API_KEY=x\n")
    monkeypatch.setenv("VAP_ENV_FILE", str(env_file))
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    vap.load_env_file()
    keys = vap.Keys.load()
    assert keys.gemini == "from-env"
    assert keys.eleven == "quoted"
    assert keys.gateway == ""


def test_routing_prefers_direct_then_gateway(monkeypatch):
    monkeypatch.delenv("VAP_PROVIDER", raising=False)
    monkeypatch.delenv("VAP_STT_BACKEND", raising=False)
    both = vap.Keys(gemini="g", eleven="e", gateway="v")
    assert vap.vision_route(both) == "direct"
    assert vap.stt_route(both, None) == "elevenlabs"
    gateway_only = vap.Keys(gemini="", eleven="", gateway="v")
    assert vap.vision_route(gateway_only) == "gateway"
    assert vap.stt_route(gateway_only, None) == "gateway"
    monkeypatch.setenv("VAP_PROVIDER", "gateway")
    assert vap.vision_route(both) == "gateway"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_default_threshold_finds_cut_between_similar_shots(tmp_path):
    clip = tmp_path / "soft.mp4"
    graph = "color=0x505050:s=320x180:d=1:r=24[a];color=0x646464:s=320x180:d=1:r=24[b];[a][b]concat=n=2:v=1"
    subprocess.run(["ffmpeg", "-v", "error", "-filter_complex", graph, str(clip)], check=True)
    info = {"video": {"width": 320, "height": 180}, "audio": None, "duration": 2.0}

    assert [s["time"] for s in vap.analyze(clip, info)["scenes"]] == [pytest.approx(1.0, abs=0.05)]
    assert vap.analyze(clip, info, 10.0)["scenes"] == []
