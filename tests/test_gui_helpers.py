"""Tests for Freefall floating GUI helpers."""

from __future__ import annotations

from pathlib import Path

from freefall.gui import build_run_command, find_env_path, load_env_into_dict, save_env_key


def test_env_load_and_save(tmp_path: Path):
    env_file = tmp_path / ".env"
    save_env_key(env_file, "GEMINI_API_KEY", "test-key-1")
    save_env_key(env_file, "OTHER_VAR", "abc")
    loaded = load_env_into_dict(env_file)
    assert loaded == {"GEMINI_API_KEY": "test-key-1", "OTHER_VAR": "abc"}

    save_env_key(env_file, "GEMINI_API_KEY", "test-key-2")
    assert load_env_into_dict(env_file)["GEMINI_API_KEY"] == "test-key-2"
    assert find_env_path(tmp_path) == env_file


def test_build_run_command():
    cmd_text = build_run_command(
        python_exe="python.exe",
        provider="gemini:gemini-3.1-flash-lite",
        decider="local",
        mode="dry-run",
        text="open notepad",
    )
    assert cmd_text == [
        "python.exe",
        "-u",
        "-m",
        "freefall.cli",
        "run",
        "--provider",
        "gemini:gemini-3.1-flash-lite",
        "--decider",
        "local",
        "--dry-run",
        "--text",
        "open notepad",
    ]

    cmd_voice = build_run_command(
        python_exe="python.exe",
        provider="gemini:gemini-3.1-flash-lite",
        decider="local",
        mode="live",
        voice=True,
        stt="whisper-local",
    )
    assert "--live" in cmd_voice
    assert "--yes-live" in cmd_voice
    assert "--voice" in cmd_voice
    assert "--stt" in cmd_voice and "whisper-local" in cmd_voice
