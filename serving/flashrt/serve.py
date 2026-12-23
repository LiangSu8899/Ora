"""FlashRT model server: Ora as FlashRT's native program for the card, behind this repository's streaming server.

    serving/flashrt/run.sh --gpu 0                       # the card's checkpoints, the real preset
    serving/flashrt/run.sh --gpu 0 --preset abc-sim      # the simulator's cameras and decode options
    serving/flashrt/run.sh --gpu 0 --robots 3            # three robots on this GPU

This file is the Ora side of the engine and holds none of it. It reads the preset (cameras, decode options, serving
context), picks the checkpoints the card is served with, and calls the server entry of the FlashRT-Nexus checkout
that ``envs/flashrt/install.sh`` pinned: the backend behind ``ora.inference.streaming`` (sessions, the several-robot
scheduler, the table of cards) lives there, the kernels in FlashRT. See README.md in this directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import runpy
import shlex
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
MODEL_DIRECTORY = {"fp8": "fp8", "mixed": "nvfp4"}  # --precision -> the suffix of .cache/models/policy-* / dflash2-*
SETUP = "Run scripts/playground_setup.sh --server-only --flashrt on this node."


def parse_arguments(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Split the launcher's options from the ones that go to the engine's own entry (after ``--``)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0, help="the GPU; its architecture selects the program")
    parser.add_argument("--port", type=int, default=18371, help="loopback only; reach it through an SSH forward")
    parser.add_argument(
        "--preset", default="real", help="cameras, decode options and context: ora/playground/presets.py"
    )
    parser.add_argument(
        "--cameras", default=None, help="HxW,HxW,HxW (top, left wrist, right wrist; default the preset's)"
    )
    parser.add_argument("--precision", choices=sorted(MODEL_DIRECTORY), default=None, help="default: the card's")
    parser.add_argument("--checkpoint", type=Path, default=None, help="a policy directory instead of .cache/models")
    parser.add_argument("--drafter", default=None, help="a DFlash2 drafter directory, or none")
    parser.add_argument("--context", type=int, default=None, help="tokens an episode may keep (default the preset's)")
    parser.add_argument("--robots", type=int, default=1, help="robots that share this model")
    parser.add_argument("--print", action="store_true", help="show the engine's arguments, do not start it")
    return parser.parse_args(argv), extra


def engine_arguments(
    options: argparse.Namespace,
    *,
    precisions: tuple[str, ...],
    preset: dict[str, Any],
    models: Path,
) -> list[str]:
    """The arguments of the engine's server entry for these options on a card served with ``precisions``.

    ``preset`` is one entry of ``ora.playground.presets.PRESETS``; ``models`` is the directory the setup installs the
    pinned checkpoints into. Raises ``ValueError`` when the card is not served with the asked precision or the
    checkpoints are not installed.
    """
    precision = options.precision or precisions[0]
    if precision not in precisions:
        raise ValueError(f"this GPU is served with --precision {' or '.join(precisions)} (got {precision})")
    cameras = (options.cameras.split(",") if options.cameras else None) or list(preset["camera_shapes"])
    if len(cameras) != len(CAMERAS):
        raise ValueError(f"--cameras names {len(CAMERAS)} cameras as HxW,HxW,HxW")
    suffix = MODEL_DIRECTORY[precision]
    checkpoint = options.checkpoint or models / f"policy-{suffix}"
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError(
            f"no policy in {checkpoint}: give --checkpoint DIR or install it "
            f"(scripts/playground_setup.sh --server-only --flashrt --precision {precision})"
        )
    arguments = ["--policy", str(checkpoint.resolve()), "--port", str(options.port)]
    arguments += ["--embodiment-id", EMBODIMENT]
    for key, shape in zip(CAMERAS, cameras, strict=True):
        arguments += ["--camera", f"{key}={shape}"]
    decode = preset["decode"]
    arguments += ["--text-temperature", str(decode["text_temperature"]), "--text-top-k", str(decode["text_top_k"])]
    arguments += ["--action-temperature", str(decode["action_temperature"])]
    arguments += ["--action-top-k", str(decode["action_top_k"])]
    arguments += ["--max-context-tokens", str(options.context or preset["serving"]["context"])]
    arguments += ["--robots", str(options.robots)]
    if options.drafter != "none":
        drafter = Path(options.drafter) if options.drafter else models / f"dflash2-{suffix}"
        if not (drafter / "draft_vocab.safetensors").is_file():
            raise ValueError(f"no DFlash2 drafter in {drafter}: give --drafter DIR (or none) or install it")
        arguments += ["--drafter", str(drafter.resolve())]
    return arguments


def main(argv: list[str] | None = None) -> None:
    options, extra = parse_arguments(argv)
    sources = Path(os.environ.get("FLASHRT_SOURCES") or ROOT / ".cache" / "flashrt").resolve()
    if not (sources / "FlashRT" / "flash_rt").is_dir() or not (sources / "FlashRT-Nexus" / "flashrt_nexus").is_dir():
        raise SystemExit(f"serve_flashrt: FlashRT sources not found in {sources}. {SETUP}")
    engine = sources / "FlashRT-Nexus" / "examples" / "ora_robot"  # the backend behind the streaming server
    os.environ["CUDA_VISIBLE_DEVICES"] = str(options.gpu)  # before torch: one GPU per server
    sys.path[:0] = [str(ROOT), str(sources / "FlashRT")]

    import torch

    from ora.playground.presets import PRESETS

    # the cards FlashRT serves Ora on (a module of the checkout, loaded by its path: no package name to clash)
    specification = importlib.util.spec_from_file_location("flashrt_ora_targets", engine / "targets.py")
    targets = sys.modules[specification.name] = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(targets)

    if options.preset not in PRESETS:
        raise SystemExit(f"serve_flashrt: unknown --preset {options.preset} (one of {', '.join(PRESETS)})")
    try:
        target = targets.target_for(torch.cuda.get_device_capability(0))
    except RuntimeError as error:
        raise SystemExit(f"serve_flashrt: GPU {options.gpu}: {error}") from error
    library = sources / "FlashRT" / "flash_rt" / f"libflashrt_hybrid_{target.library}.so"
    if not library.is_file():
        raise SystemExit(f"serve_flashrt: {library.name} is not built for this node's GPU. {SETUP}")
    models = Path(os.environ.get("MODELS_DIR") or ROOT / ".cache" / "models")
    try:
        arguments = engine_arguments(
            options, precisions=tuple(target.precisions), preset=PRESETS[options.preset], models=models
        )
    except ValueError as error:
        raise SystemExit(f"serve_flashrt: {error}") from error
    # Nexus argparse uses the last value. Forward engine options without letting them change the bind address.
    arguments += [*extra, "--host", "127.0.0.1"]
    if options.print:
        print(shlex.join(arguments))
        return

    os.chdir(ROOT)  # resolve user-supplied paths in the caller's directory before entering the Ora checkout
    sys.argv = [str(engine / "serve.py"), *arguments]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
