"""Floatable, resizable Windows/cross-platform desktop GUI for Freefall."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

DEFAULT_PROVIDER = "gemini:gemini-3.1-flash-lite"
DEFAULT_DECIDER = "local"
DEFAULT_STT = "parakeet:v3"
STT_PRESETS = (
    "parakeet:v3",
    "whisper:small",
    "openai:gpt-4o-mini-transcribe",
    "deepgram",
    "whisper-local",
)
PROVIDER_PRESETS = (
    "gemini:gemini-3.1-flash-lite",
    "openrouter:google/gemini-3.1-flash-lite",
    "openai:gpt-4o",
    "ollama:qwen2.5vl:3b",
    "fake:demo",
)


def find_env_path(start: Path | None = None) -> Path:
    """Locate `.env` in cwd or parent repo root, defaulting to cwd/.env."""
    root = start or Path.cwd()
    for candidate in (root / ".env", root.parent / ".env"):
        if candidate.is_file():
            return candidate
    return root / ".env"


def load_env_into_dict(env_path: Path) -> dict[str, str]:
    """Load key=value pairs from `.env` without mutating process env."""
    if not env_path.is_file():
        return {}
    raw = dotenv_values(env_path)
    return {k: v for k, v in raw.items() if k and v is not None}


def save_env_key(env_path: Path, key: str, value: str) -> None:
    """Insert or update a key in `.env`, preserving unrelated lines."""
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
    prefix = f"{key}="
    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.startswith(prefix):
            if value:
                new_lines.append(f"{key}={value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated and value:
        new_lines.append(f"{key}={value}")
    env_path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")


def build_run_command(
    *,
    python_exe: str,
    provider: str,
    decider: str,
    mode: str,
    text: str = "",
    voice: bool = False,
    stt: str = DEFAULT_STT,
    debug: bool = False,
) -> list[str]:
    """Construct the `freefall.cli run` command list."""
    cmd = [
        python_exe,
        "-u",
        "-m",
        "freefall.cli",
        "run",
        "--provider",
        provider.strip() or DEFAULT_PROVIDER,
        "--decider",
        decider.strip() or DEFAULT_DECIDER,
    ]
    if mode == "live":
        cmd.extend(["--live", "--yes-live"])
    else:
        cmd.append("--dry-run")

    if voice:
        cmd.append("--voice")
        if stt.strip():
            cmd.extend(["--stt", stt.strip()])
    elif text.strip():
        cmd.extend(["--text", text.strip()])
    return cmd


class FreefallFloatingApp:
    """Floatable, resizable CustomTkinter companion window for Freefall."""

    def __init__(self, env_path: Path | None = None) -> None:
        import customtkinter as ctk

        self._ctk = ctk
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.env_path = env_path or find_env_path()
        self.env_vars = load_env_into_dict(self.env_path)
        self._proc: subprocess.Popen[str] | None = None
        self._log_queue: queue.Queue[str] = queue.Queue()
        self._compact = False
        self._settings_open = False

        self.root = ctk.CTk()
        self.root.title("Freefall Floating Companion")
        self.root.geometry("430x620+40+80")
        self.root.minsize(320, 155)
        self.root.attributes("-topmost", True)

        self._build_ui()
        self._poll_logs()

    def _build_ui(self) -> None:
        ctk = self._ctk
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(4, weight=1)

        # --- Top floating toolbar ---
        top = ctk.CTkFrame(self.root, corner_radius=10)
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        top.grid_columnconfigure(1, weight=1)

        self.status_dot = ctk.CTkLabel(top, text="● Idle", text_color="#6ee7b7", font=("Segoe UI", 12, "bold"))
        self.status_dot.grid(row=0, column=0, padx=(10, 6), pady=6)

        self.topmost_var = ctk.BooleanVar(value=True)
        self.topmost_chk = ctk.CTkCheckBox(
            top,
            text="Float",
            variable=self.topmost_var,
            command=self._toggle_topmost,
            width=56,
            checkbox_width=18,
            checkbox_height=18,
        )
        self.topmost_chk.grid(row=0, column=1, sticky="w", padx=4)

        self.debug_var = ctk.BooleanVar(value=False)
        self.debug_chk = ctk.CTkCheckBox(
            top,
            text="Debug",
            variable=self.debug_var,
            width=60,
            checkbox_width=18,
            checkbox_height=18,
        )
        self.debug_chk.grid(row=0, column=2, sticky="w", padx=2)

        ctk.CTkButton(top, text="◀", width=28, command=lambda: self._snap("left")).grid(row=0, column=3, padx=2)
        ctk.CTkButton(top, text="▶", width=28, command=lambda: self._snap("right")).grid(row=0, column=4, padx=2)
        self.compact_btn = ctk.CTkButton(top, text="Cloud", width=56, command=self._toggle_compact)
        self.compact_btn.grid(row=0, column=5, padx=2)
        ctk.CTkButton(top, text="⚙", width=32, command=self._toggle_settings).grid(row=0, column=6, padx=(2, 6))

        # --- Collapsible Settings Drawer ---
        self.settings_frame = ctk.CTkFrame(self.root, corner_radius=10)
        self.settings_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(self.settings_frame, text="Provider:").grid(row=0, column=0, padx=8, pady=4, sticky="w")
        self.provider_var = ctk.StringVar(value=DEFAULT_PROVIDER)
        self.provider_menu = ctk.CTkComboBox(
            self.settings_frame, values=list(PROVIDER_PRESETS), variable=self.provider_var
        )
        self.provider_menu.grid(row=0, column=1, padx=8, pady=4, sticky="ew")

        ctk.CTkLabel(self.settings_frame, text="Mode:").grid(row=1, column=0, padx=8, pady=4, sticky="w")
        self.mode_var = ctk.StringVar(value="dry-run")
        self.mode_seg = ctk.CTkSegmentedButton(self.settings_frame, values=["dry-run", "live"], variable=self.mode_var)
        self.mode_seg.grid(row=1, column=1, padx=8, pady=4, sticky="ew")

        ctk.CTkLabel(self.settings_frame, text="Gemini Key:").grid(row=2, column=0, padx=8, pady=4, sticky="w")
        self.key_entry = ctk.CTkEntry(self.settings_frame, show="*", placeholder_text="GEMINI_API_KEY")
        if self.env_vars.get("GEMINI_API_KEY"):
            self.key_entry.insert(0, self.env_vars["GEMINI_API_KEY"])
        self.key_entry.grid(row=2, column=1, padx=8, pady=4, sticky="ew")

        ctk.CTkLabel(self.settings_frame, text="STT:").grid(row=3, column=0, padx=8, pady=4, sticky="w")
        self.stt_var = ctk.StringVar(value=DEFAULT_STT)
        self.stt_entry = ctk.CTkComboBox(self.settings_frame, values=list(STT_PRESETS), variable=self.stt_var)
        self.stt_entry.grid(row=3, column=1, padx=8, pady=4, sticky="ew")

        ctk.CTkButton(self.settings_frame, text="Save .env", command=self._save_settings, height=28).grid(
            row=4, column=0, columnspan=2, padx=8, pady=(4, 8), sticky="ew"
        )

        # --- Prompt + Voice + Stop Bar ---
        ctrl = ctk.CTkFrame(self.root, corner_radius=10)
        ctrl.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        ctrl.grid_columnconfigure(0, weight=1)

        self.prompt_entry = ctk.CTkEntry(ctrl, placeholder_text="Ask Freefall to do something...")
        self.prompt_entry.grid(row=0, column=0, columnspan=3, padx=8, pady=(8, 6), sticky="ew")
        self.prompt_entry.bind("<Return>", lambda _e: self._run_text())

        self.run_btn = ctk.CTkButton(ctrl, text="Run", command=self._run_text)
        self.run_btn.grid(row=1, column=0, padx=(8, 4), pady=(0, 8), sticky="ew")

        self.mic_btn = ctk.CTkButton(ctrl, text="🎤 Voice", fg_color="#2563eb", command=self._run_voice)
        self.mic_btn.grid(row=1, column=1, padx=4, pady=(0, 8), sticky="ew")

        self.stop_btn = ctk.CTkButton(
            ctrl, text="■ Stop", fg_color="#dc2626", hover_color="#b91c1c", command=self._stop_run
        )
        self.stop_btn.grid(row=1, column=2, padx=(4, 8), pady=(0, 8), sticky="ew")

        # --- Interactive Confirmation Bar (for live-mode safety prompts) ---
        self.confirm_frame = ctk.CTkFrame(self.root, corner_radius=8, fg_color="#1e293b")
        self.confirm_frame.grid(row=3, column=0, sticky="ew", padx=8, pady=(2, 2))
        self.confirm_frame.grid_columnconfigure(0, weight=1)
        self.confirm_lbl = ctk.CTkLabel(
            self.confirm_frame, text="Confirm action:", font=("Segoe UI", 11), text_color="#cbd5e1"
        )
        self.confirm_lbl.grid(row=0, column=0, padx=(8, 4), pady=4, sticky="w")
        self.yes_btn = ctk.CTkButton(
            self.confirm_frame, text="✓ Yes", width=64, height=26, fg_color="#16a34a", command=lambda: self._send_stdin("y")
        )
        self.yes_btn.grid(row=0, column=1, padx=3, pady=4)
        self.no_btn = ctk.CTkButton(
            self.confirm_frame, text="✕ No", width=64, height=26, fg_color="#dc2626", command=lambda: self._send_stdin("n")
        )
        self.no_btn.grid(row=0, column=2, padx=(3, 8), pady=4)

        # --- Live Action Log ---
        self.log_box = ctk.CTkTextbox(self.root, font=("Consolas", 11), wrap="word")
        self.log_box.grid(row=4, column=0, sticky="nsew", padx=8, pady=(4, 8))
        self._append_log(f"Loaded .env: {self.env_path} (GEMINI_API_KEY={'set' if self.env_vars.get('GEMINI_API_KEY') else 'missing'})\n")

    def _toggle_topmost(self) -> None:
        self.root.attributes("-topmost", bool(self.topmost_var.get()))

    def _snap(self, side: str) -> None:
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w = max(360, self.root.winfo_width())
        h = min(sh - 80, max(500, self.root.winfo_height()))
        x = 16 if side == "left" else max(16, sw - w - 16)
        self.root.geometry(f"{w}x{h}+{x}+40")

    def _toggle_compact(self) -> None:
        self._compact = not self._compact
        if self._compact:
            self.log_box.grid_remove()
            self.confirm_frame.grid_remove()
            self.settings_frame.grid_remove()
            self._settings_open = False
            self.compact_btn.configure(text="Expand")
            self.root.geometry("360x155")
        else:
            self.confirm_frame.grid(row=3, column=0, sticky="ew", padx=8, pady=(2, 2))
            self.log_box.grid(row=4, column=0, sticky="nsew", padx=8, pady=(4, 8))
            self.compact_btn.configure(text="Cloud")
            self.root.geometry("430x620")

    def _toggle_settings(self) -> None:
        if self._compact:
            self._toggle_compact()
        self._settings_open = not self._settings_open
        if self._settings_open:
            self.settings_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=4)
        else:
            self.settings_frame.grid_remove()

    def _save_settings(self) -> None:
        key = self.key_entry.get().strip()
        save_env_key(self.env_path, "GEMINI_API_KEY", key)
        self.env_vars = load_env_into_dict(self.env_path)
        self._append_log(f"Saved GEMINI_API_KEY to {self.env_path}\n")

    def _append_log(self, text: str) -> None:
        self.log_box.insert("end", text)
        self.log_box.see("end")

    def _set_running(self, running: bool) -> None:
        if running:
            self.status_dot.configure(text="● Running", text_color="#fbbf24")
            self.run_btn.configure(state="disabled")
            self.mic_btn.configure(state="disabled")
        else:
            self.status_dot.configure(text="● Idle", text_color="#6ee7b7")
            self.run_btn.configure(state="normal")
            self.mic_btn.configure(state="normal")

    def _send_stdin(self, answer: str) -> None:
        if self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(answer + "\n")
                self._proc.stdin.flush()
                self._append_log(f"> sent '{answer}'\n")
            except OSError as exc:
                self._append_log(f"[stdin error: {exc}]\n")

    def _launch(self, cmd: list[str]) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._append_log("A run is already active. Click Stop first.\n")
            return
        env = dict(os.environ)
        env.update(load_env_into_dict(self.env_path))
        if self.key_entry.get().strip():
            env["GEMINI_API_KEY"] = self.key_entry.get().strip()
        if self.debug_var.get():
            env["FREEFALL_DEBUG"] = "1"
            env["PYTHONUNBUFFERED"] = "1"

        self._set_running(True)
        if self.debug_var.get():
            self._append_log(f"\n[DEBUG] mode={self.mode_var.get()} provider={self.provider_var.get()} stt={self.stt_var.get()}\n")
        self._append_log(f"\n$ {' '.join(cmd[3:])}\n")

        def worker() -> None:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                self._proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._log_queue.put(line)
                code = proc.wait()
                self._log_queue.put(f"[exited with code {code}]\n")
            except Exception as exc:
                self._log_queue.put(f"[error: {exc}]\n")
            finally:
                self._log_queue.put("__DONE__")

        threading.Thread(target=worker, daemon=True).start()

    def _run_text(self) -> None:
        text = self.prompt_entry.get().strip()
        if not text:
            return
        cmd = build_run_command(
            python_exe=sys.executable,
            provider=self.provider_var.get(),
            decider=DEFAULT_DECIDER,
            mode=self.mode_var.get(),
            text=text,
            debug=self.debug_var.get(),
        )
        self._launch(cmd)

    def _run_voice(self) -> None:
        cmd = build_run_command(
            python_exe=sys.executable,
            provider=self.provider_var.get(),
            decider=DEFAULT_DECIDER,
            mode=self.mode_var.get(),
            voice=True,
            stt=self.stt_entry.get(),
            debug=self.debug_var.get(),
        )
        self._launch(cmd)

    def _stop_run(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._append_log("[stopped by user]\n")

    def _poll_logs(self) -> None:
        while True:
            try:
                msg = self._log_queue.get_nowait()
            except queue.Empty:
                break
            if msg == "__DONE__":
                self._proc = None
                self._set_running(False)
            else:
                self._append_log(msg)
        self.root.after(80, self._poll_logs)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    FreefallFloatingApp().run()


if __name__ == "__main__":
    main()
