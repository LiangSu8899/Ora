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


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], []),
        (["--checkpoint", "explicit"], ["--skip-policy"]),
        (["--drafter", "explicit"], ["--skip-drafter"]),
        (["--checkpoint", "explicit", "--drafter", "none"], ["--skip-policy", "--skip-drafter"]),
    ],
)
def test_setup_skips_only_explicit_overrides(node, tmp_path, args, expected):
    node.update(CHECKPOINT="old-policy", DRAFTER="old-drafter")
    _script(tmp_path / "scripts/playground_setup.sh", 'echo "$@" > "$HOME/setup"')
    result = _launch(node, "--setup", *args)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "setup").read_text().split() == ["--flashrt", "--server-only", *expected]


def _downloads(node, *args):
    tools = Path(node["HOME"]) / "bin"
    _script(tools / "nvidia-smi", 'echo "$CAPS"')
    _script(tools / "uv", 'while [[ $1 != --components ]]; do shift; done; shift; echo "download $*"')
    result = subprocess.run(
        ["bash", "scripts/playground_setup.sh", "--models-only", *args],
        cwd=node["HOME"],
        env=node,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("download ")]


FP8 = ["policy-fp8", "dflash2-fp8"]
NVFP4 = ["policy-nvfp4", "dflash2-nvfp4"]


@pytest.mark.parametrize(
    "caps, args, expected",
    [
        ("9.0\n9.0", [], [FP8]),
        ("8.0", [], [NVFP4]),
        ("11.0\n12.0", [], [NVFP4]),
        ("8.0\n9.0\n12.0", [], [FP8, NVFP4]),
        ("9.0\n8.0", ["--skip-policy"], [["dflash2-fp8"], ["dflash2-nvfp4"]]),
        ("9.0\n8.0", ["--skip-drafter"], [["policy-fp8"], ["policy-nvfp4"]]),
        ("8.6\n9.0", [], [FP8]),
        ("8.0\n9.0", ["--precision", "mixed"], [NVFP4]),
        ("8.0\n9.0", ["--precision", "fp8"], [FP8]),
    ],
)
def test_setup_installs_distinct_pairs(node, caps, args, expected):
    assert _downloads(dict(node, CAPS=caps), "--flashrt", *args) == expected


@pytest.mark.parametrize("engine", ["--flashrt", "--trt", "--sglang"])
def test_unsuffixed_cache_is_only_reused_by_other_engines(node, tmp_path, engine):
    for name in ("policy", "dflash2"):
        folder = tmp_path / ".cache/models" / name
        folder.mkdir(parents=True)
        for file in ("config.json", "model.safetensors"):
            (folder / file).write_text("bf16")
    assert _downloads(dict(node, CAPS="9.0"), engine) == ([FP8] if engine == "--flashrt" else [])


def test_generic_bf16_sources_are_not_copied_to_quantized_directories(node):
    node.update(CAPS="9.0\n8.0", CHECKPOINT_URI="/missing/bf16", DRAFTER_URI="/missing/bf16")
    assert _downloads(node, "--flashrt") == [FP8, NVFP4]


def test_explicit_mixed_policy_and_existing_drafter_are_reused(node, tmp_path):
    source = tmp_path / "local nvfp4"
    models = tmp_path / ".cache/models"
    for path in (source, models / "dflash2-nvfp4"):
        path.mkdir(parents=True)
        for file in ("model.safetensors", "config.json", "draft_vocab.safetensors"):
            (path / file).write_text("nvfp4")
    node["MIXED_CHECKPOINT_URI"] = str(source)
    for _ in range(2):
        assert _downloads(node, "--flashrt", "--precision", "mixed") == []
        assert (models / "policy-nvfp4/model.safetensors").read_text() == "nvfp4"


def test_unsupported_cards_do_not_trigger_an_arbitrary_download(node):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _downloads(dict(node, CAPS="8.6"), "--flashrt")
    assert "no supported FlashRT GPUs" in error.value.stderr
