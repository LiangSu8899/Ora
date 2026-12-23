"""Exercise the playground scripts without GPUs, downloads or a user's tmux server."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.skipif(sys.platform != "linux", reason="Linux playground scripts")]
ROOT = Path(__file__).resolve().parents[3]


def _script(path, body):
    path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
    path.chmod(0o755)


@pytest.fixture
def node(tmp_path):
    for name in ("scripts/playground.sh", "scripts/playground_setup.sh", "ora/playground/presets.py"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, target)
    tools = tmp_path / "bin"
    tools.mkdir()
    _script(tools / "sleep", ":")
    _script(
        tools / "tmux",
        """
case "$1" in
  new) echo ORA_NATIVE_READY > "$HOME/logs/demo-flashrt-0.log"
       echo "${!#}" > "$HOME/command" ;;
  has-session) [[ $LISTENER != exited ]] ;;
  kill-session) echo "$3" > "$HOME/stopped" ;;
esac
""",
    )
    _script(
        tools / "awk",
        """
case "$LISTENER" in
  delayed) if [[ ! -e $HOME/polled ]]; then touch "$HOME/polled"; exit 0; fi ;;
  timeout) exit 0 ;;
  wildcard) echo 00000000:47C3; exit 0 ;;
esac
echo 0100007F:47C3
""",
    )
    return {
        "HOME": str(tmp_path),
        "PATH": f"{tools}:{os.defpath}",
        "FLASHRT_PYTHON": sys.executable,
        "PLAYGROUND_NCPU": "1",
        "LISTENER": "ready",
    }


def _launch(node, *args):
    return subprocess.run(
        ["bash", "scripts/playground.sh", "--engine", "flashrt", "--gpus", "0", "--stations", "0", *args],
        env=node,
        cwd=node["HOME"],
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "listener, message",
    [
        ("ready", "Model ready"),
        ("delayed", "Model ready"),
        ("timeout", "not listening"),
        ("exited", "exited"),
        ("wildcard", "not loopback"),
    ],
)
def test_listener_after_warmup(node, tmp_path, listener, message):
    result = _launch(dict(node, LISTENER=listener))
    assert (result.returncode == 0) == (message == "Model ready"), result.stderr
    assert message in result.stdout + result.stderr
    if listener == "wildcard":
        assert (tmp_path / "stopped").read_text().strip() == "demo-flashrt-0"


@pytest.mark.parametrize("custom", [False, True])
def test_tmux_uses_current_paths_even_when_the_server_has_old_values(node, tmp_path, custom):
    runner = tmp_path / "serving/flashrt/run.sh"
    runner.parent.mkdir(parents=True)
    shutil.copy(ROOT / "serving/flashrt/run.sh", runner)
    runner.chmod(0o755)
    paths = {
        "MODELS_DIR": str(tmp_path / ".cache/models"),
        "FLASHRT_SOURCES": str(tmp_path / ".cache/flashrt"),
        "FLASHRT_PYTHON": str(tmp_path / "envs/flashrt/.venv/bin/python"),
        "PLAYGROUND_ENV": str(tmp_path / "playground.env"),
    }
    if custom:
        paths = {key: f"custom files/{key}" for key in paths}
        node.update(PLAYGROUND_ENV=paths["PLAYGROUND_ENV"], ASSETS="custom files")
        config = tmp_path / paths["PLAYGROUND_ENV"]
        config.parent.mkdir()
        config.write_text(
            'MODELS_DIR="$ASSETS/MODELS_DIR"\nFLASHRT_SOURCES="$ASSETS/FLASHRT_SOURCES"\n'
            'FLASHRT_PYTHON="$ASSETS/FLASHRT_PYTHON"\nFRT_SM90_LONG=fp8\nCUDA_DEVICE_ORDER=PCI_BUS_ID\n'
        )
        paths["FRT_SM90_LONG"] = "fp8"
        paths["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # the file's other settings reach the server as well
    else:
        del node["FLASHRT_PYTHON"]
    python = tmp_path / paths["FLASHRT_PYTHON"]
    python.parent.mkdir(parents=True, exist_ok=True)
    _script(python, f'if [[ $1 == -c ]]; then exec "{sys.executable}" "$@"; fi\n' + 'env > "$HOME/actual"')
    result = _launch(node)
    assert result.returncode == 0, result.stderr
    old = dict(node, ASSETS="/stale", **dict.fromkeys(paths, "/stale"))
    subprocess.run(["bash", str(tmp_path / "command")], cwd=tmp_path.parent, env=old, check=True, timeout=10)
    actual = dict(line.split("=", 1) for line in (tmp_path / "actual").read_text().splitlines())
    assert {key: actual[key] for key in paths} == paths
