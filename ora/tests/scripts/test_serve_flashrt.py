"""CPU tests for the FlashRT server entry point (serving/flashrt/serve.py): no FlashRT checkout, no GPU."""

import importlib.util
from pathlib import Path

import pytest

from ora.playground.presets import PRESETS

pytestmark = pytest.mark.cpu

_PATH = Path(__file__).resolve().parents[3] / "serving" / "flashrt" / "serve.py"
_SPEC = importlib.util.spec_from_file_location("serve_flashrt", _PATH)
serve = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(serve)


@pytest.fixture
def models(tmp_path):
    for suffix in ("fp8", "nvfp4"):
        (tmp_path / f"policy-{suffix}").mkdir()
        (tmp_path / f"policy-{suffix}" / "model.safetensors").touch()
        (tmp_path / f"dflash2-{suffix}").mkdir()
        (tmp_path / f"dflash2-{suffix}" / "draft_vocab.safetensors").touch()
    return tmp_path


def _arguments(argv, models, precisions=("fp8", "mixed"), preset=None):
    options, extra = serve.parse_arguments(argv)
    arguments = serve.engine_arguments(
        options, precisions=precisions, preset=PRESETS[preset or options.preset], models=models
    )
    return arguments, extra


def _value(arguments, name):
    return [arguments[i + 1] for i, a in enumerate(arguments) if a == name]


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_preset_gives_cameras_decode_options_and_context(models, preset):
    arguments, _ = _arguments(["--preset", preset], models)
    cameras = PRESETS[preset]["camera_shapes"]
    assert _value(arguments, "--camera") == [f"{key}={shape}" for key, shape in zip(serve.CAMERAS, cameras)]
    decode = PRESETS[preset]["decode"]
    for option, key in (
        ("--text-temperature", "text_temperature"),
        ("--text-top-k", "text_top_k"),
        ("--action-temperature", "action_temperature"),
        ("--action-top-k", "action_top_k"),
    ):
        assert _value(arguments, option) == [str(decode[key])]
    assert _value(arguments, "--max-context-tokens") == [str(PRESETS[preset]["serving"]["context"])]
    assert _value(arguments, "--host") == ["127.0.0.1"]


def test_card_decides_the_default_checkpoints(models):
    hopper, _ = _arguments([], models, precisions=("fp8", "mixed"))
    assert _value(hopper, "--policy") == [str(models / "policy-fp8")]
    assert _value(hopper, "--drafter") == [str(models / "dflash2-fp8")]
    other, _ = _arguments([], models, precisions=("mixed",))
    assert _value(other, "--policy") == [str(models / "policy-nvfp4")]
    assert _value(other, "--drafter") == [str(models / "dflash2-nvfp4")]
    mixed, _ = _arguments(["--precision", "mixed"], models, precisions=("fp8", "mixed"))
    assert _value(mixed, "--policy") == [str(models / "policy-nvfp4")]


def test_precision_outside_the_cards_is_refused(models):
    with pytest.raises(ValueError, match="served with --precision mixed"):
        _arguments(["--precision", "fp8"], models, precisions=("mixed",))


def test_options_override_the_preset(models):
    arguments, extra = _arguments(
        ["--cameras", "224x224,224x224,224x224", "--context", "16384", "--robots", "3", "--port", "18400",
         "--drafter", "none", "--", "--no-speculate", "--latency-trace", "trace.jsonl"],
        models,
    )  # fmt: skip
    assert _value(arguments, "--camera") == [f"{key}=224x224" for key in serve.CAMERAS]
    assert _value(arguments, "--max-context-tokens") == ["16384"]
    assert _value(arguments, "--robots") == ["3"]
    assert _value(arguments, "--port") == ["18400"]
    assert "--drafter" not in arguments
    assert extra == ["--no-speculate", "--latency-trace", "trace.jsonl"]


def test_missing_checkpoints_name_the_setup(tmp_path, models):
    with pytest.raises(ValueError, match="playground_setup.sh --server-only --flashrt --precision fp8"):
        _arguments([], tmp_path / "empty")
    (models / "dflash2-fp8" / "draft_vocab.safetensors").unlink()
    with pytest.raises(ValueError, match="no DFlash2 drafter"):
        _arguments([], models)
    with pytest.raises(ValueError, match="names 3 cameras"):
        _arguments(["--cameras", "224x224"], models)


def test_given_directories_are_used(models, tmp_path):
    policy, drafter = tmp_path / "my-policy", tmp_path / "my-drafter"
    for directory, name in ((policy, "model.safetensors"), (drafter, "draft_vocab.safetensors")):
        directory.mkdir()
        (directory / name).touch()
    arguments, _ = _arguments(["--checkpoint", str(policy), "--drafter", str(drafter)], models)
    assert _value(arguments, "--policy") == [str(policy)]
    assert _value(arguments, "--drafter") == [str(drafter)]
