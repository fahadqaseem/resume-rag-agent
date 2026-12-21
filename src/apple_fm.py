"""Python bridge to Apple's on-device FoundationModels framework (macOS 26+).

Compiles `src/apple_fm_cli.swift` into `.build/apple_fm_cli` on first use using
`swiftc` from Xcode Command Line Tools (no full Xcode installation required).
Uses `DynamicGenerationSchema` for typed relevance grading and creates a fresh
`LanguageModelSession` per call to stay well inside the 4,096-token budget.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parent.parent
SWIFT_SRC = ROOT / "src" / "apple_fm_cli.swift"
BIN_PATH = ROOT / ".build" / "apple_fm_cli"

GRADE_INSTRUCTIONS = (
    "You are a strict relevance grader for a resume RAG pipeline. "
    "Evaluate whether the excerpt helps answer the question (accept synonyms like iOS for iPhone/mobile)."
)


def ensure_binary() -> Path:
    if BIN_PATH.exists() and BIN_PATH.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return BIN_PATH
    if sys.platform != "darwin":
        raise RuntimeError("Apple on-device Foundation Models require macOS 26+ on Apple Silicon.")
    if shutil.which("swiftc") is None:
        raise RuntimeError("`swiftc` not found. Install Xcode Command Line Tools (`xcode-select --install`).")
    BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["swiftc", "-O", "-parse-as-library", str(SWIFT_SRC), "-o", str(BIN_PATH)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile Apple FM bridge: {proc.stderr.strip()}")
    return BIN_PATH


def _call_bridge(payload: dict, timeout: int = 60) -> dict:
    binary = ensure_binary()
    proc = subprocess.run(
        [str(binary)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(proc.stderr.strip() or f"Apple FM exited with code {proc.returncode}")
    data = json.loads(stdout)
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def is_available() -> Tuple[bool, str]:
    try:
        binary = ensure_binary()
        proc = subprocess.run([str(binary), "--check"], capture_output=True, text=True, timeout=15)
        data = json.loads(proc.stdout.strip())
        return bool(data.get("available")), str(data.get("status", "unknown"))
    except Exception as e:
        return False, str(e)


def grade_chunk(question: str, excerpt: str) -> Tuple[bool, str]:
    prompt = f"Question: {question}\n\nExcerpt:\n{excerpt}"
    data = _call_bridge({"mode": "grade", "instructions": GRADE_INSTRUCTIONS, "prompt": prompt})
    return bool(data.get("relevant", False)), str(data.get("reason", ""))


def generate(instructions: str, prompt: str) -> str:
    data = _call_bridge({"mode": "generate", "instructions": instructions, "prompt": prompt})
    return str(data.get("text", "")).strip()
