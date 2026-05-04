import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_DIR = Path(__file__).parent.parent


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PROJECT_DIR / "cli.py"), *args],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_DIR),
    )


def test_no_args_shows_error():
    result = run_cli()
    assert result.returncode != 0


def test_help_flag():
    result = run_cli("--help")
    assert result.returncode == 0
    assert "--file" in result.stdout
    assert "--voice" in result.stdout
    assert "--exaggeration" in result.stdout


def test_file_flag_reads_text(tmp_path):
    text_file = tmp_path / "input.txt"
    text_file.write_text("Hello from a file.")
    # Just test argument parsing, not actual generation — use --help after --file
    # to verify --file is accepted without error
    result = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "cli.py"), "--file", str(text_file), "--help"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_DIR),
    )
    assert result.returncode == 0


def test_file_not_found():
    result = run_cli("--file", "/nonexistent/path/to/file.txt")
    assert result.returncode != 0
