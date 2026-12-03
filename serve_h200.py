"""Start one H200 model service for the test client."""

import argparse
import os
from pathlib import Path
import sys

from run_test import BENCHMARKS, ROOT, select_config


def server_args(config, args):
    static = args.benchmark != "sse"
    extras = (
        config.get("static_serve_args", config["serve_args"])
        if static
        else config["serve_args"]
    )
    checkpoint = str(args.checkpoint.resolve())
    extras = [
        value.replace("{code}", str(ROOT)).replace("{checkpoint}", checkpoint)
        for value in extras
    ]
    return [
        "vllm",
        "serve",
        checkpoint,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        args.model,
        "--tensor-parallel-size",
        str(config["tensor_parallel_size"]),
        "--max-num-seqs",
        "1",
        *extras,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="sse")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = select_config(parser, args)
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint must be a local checkpoint directory.")
    if config["family"] == "molmopoint":
        parser.error(
            "Use a dedicated MolmoPoint service that returns native point metadata with each answer."
        )

    import torch

    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    required = config["tensor_parallel_size"]
    if len(devices) < required or any("H200" not in name for name in devices):
        parser.error(
            f"Expose at least {required} NVIDIA H200 devices with CUDA_VISIBLE_DEVICES."
        )

    command = server_args(config, args)
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    if config["family"] == "points_gui":
        from families.points_gui.vllm_plugin import register
        from vllm.entrypoints.cli.main import main as vllm_main

        os.environ["PYTHONPATH"] = (
            str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
        )
        register()
        sys.argv = command
        return vllm_main()
    if config["environment"] == "tars073":
        # The legacy release exposes the server as a Python module.
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            *command[2:],
        ]
    os.execvp(command[0], command)


if __name__ == "__main__":
    sys.exit(main())
