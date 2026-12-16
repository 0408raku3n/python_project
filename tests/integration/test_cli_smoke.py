"""Проверки установленной команды в отдельном процессе."""

import os
import re
import subprocess
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path


def run_cli(flag: str, working_directory: Path) -> subprocess.CompletedProcess[str]:
    executable_name = "semantic-knowledge.exe" if sys.platform == "win32" else "semantic-knowledge"
    executable = Path(sysconfig.get_path("scripts")) / executable_name
    return subprocess.run(
        [str(executable), flag],
        cwd=working_directory,
        check=False,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=15,
    )


def test_cli_help(tmp_path: Path) -> None:
    result = run_cli("--help", tmp_path)

    assert result.returncode == 0, result.stderr
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout)
    assert "--version" in help_text


def test_cli_version(tmp_path: Path) -> None:
    result = run_cli("--version", tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == version("semantic-knowledge")
