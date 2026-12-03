"""Run one checkpoint and mode on the selected benchmark folder."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean, variance
import sys
import uuid
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from samples import STATIC, FULL_SSE_SIZE, read_samples

ROOT = Path(__file__).resolve().parent
BENCHMARKS = ("sse", *STATIC)


def configurations():
    return json.loads((ROOT / "models.json").read_text())


def select_config(parser, args):
    for config in configurations():
        if (config["model"], config["mode"]) == (args.model, args.mode):
            return config
    parser.error("Select a model and mode listed by --list-models.")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Service:
    def __init__(self, base_url, model_id, config):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model_id
        self.family = config["family"]
        self.mode = config["mode"]
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.headers = {"Content-Type": "application/json"}
        if os.environ.get("SSE_API_KEY"):
            self.headers["Authorization"] = "Bearer " + os.environ["SSE_API_KEY"]

    def __call__(self, payload):
        body = {**payload, "model": self.model, "stream": False, "n": 1}
        if self.family == "holo2":
            body["chat_template_kwargs"] = {"thinking": self.mode == "think"}
        headers = {**self.headers, "X-SSEB-Request-ID": uuid.uuid4().hex}
        request = Request(self.url, data=json.dumps(body).encode(), headers=headers)
        with self.opener.open(request, timeout=1800) as response:
            reply = json.load(response)
        if len(reply.get("choices", [])) != 1:
            raise RuntimeError("Expected one completed answer from the H200 service.")
        return reply


def read_human_times(samples, path):
    explicit = None
    if path is not None:
        explicit = json.loads(path.read_text())
        if not isinstance(explicit, dict):
            raise ValueError(
                "Expected a JSON object mapping sample IDs to expert times."
            )
    times = {}
    for sample in samples:
        value = (
            explicit.get(sample.id)
            if explicit is not None
            else sample.annotation.get(
                "human_mean_ms", sample.annotation.get("human_mean")
            )
        )
        if (explicit is not None or value is not None) and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError(f"Invalid human reference in milliseconds for {sample.id}")
        times[sample.id] = value
    return times


def run_metrics(outcomes, is_static):
    correct, spatial, latency, human = zip(*outcomes)
    metrics = {"acc": 100 * fmean(correct), "mean_latency_ms": fmean(latency)}
    if not is_static:
        metrics["acc_s"] = 100 * fmean(spatial)
    if all(h is not None for h in human):
        # Section 3.4 pairs each verdict and latency with its own expert time.
        metrics["h_gate"] = (100 / 3) * fmean(
            1 + c + (c * h - t) / (h + t) for c, t, h in zip(correct, latency, human)
        )
        metrics["acc_at_human"] = 100 * fmean(
            c and t <= h for c, t, h in zip(correct, latency, human)
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--list-models", action="store_true")
    commands.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="sse")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--mode")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model-name")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--runs", type=int, default=5, help="Sequential evaluation runs (default: 5)."
    )
    parser.add_argument(
        "--human-times",
        type=Path,
        help="JSON mapping sample ID to expert mean time in milliseconds.",
    )
    args = parser.parse_args()
    if args.list_models:
        for c in configurations():
            print(
                c["family"],
                c["model"],
                c["mode"],
                c["checkpoint"],
                c["environment"],
                sep="\t",
            )
        return 0
    if args.benchmark == "sse" and (
        args.data_dir is None or (args.data_dir / "data").is_dir()
    ):
        from hf_samples import read_hf_samples

        samples = list(read_hf_samples(args.data_dir))
    elif args.data_dir is not None:
        samples = list(read_samples(args.data_dir.resolve(), args.benchmark))
    else:
        parser.error("--data-dir is required for static benchmarks.")
    if not samples:
        parser.error("The selected dataset folder is empty.")
    human_times = read_human_times(samples, args.human_times)
    if args.check_inputs:
        if args.benchmark == "sse":
            from video_test import VideoTask

            for sample in samples:
                VideoTask(sample.annotation, sample_id=sample.id)
            print(f"{len(samples)} SS-E tasks found. Full benchmark: {FULL_SSE_SIZE}.")
        else:
            print(f"{len(samples)} {args.benchmark} tasks found.")
        return 0

    config = select_config(parser, args)
    if args.runs < 1:
        parser.error("--runs must be positive.")
    if args.checkpoint is None or not args.checkpoint.is_dir() or args.output is None:
        parser.error(
            "Provide a local --checkpoint directory and a new --output JSONL path."
        )
    is_static = args.benchmark != "sse"
    from family import make_agent

    if is_static:
        from static_test import evaluate_static
    else:
        from video_test import evaluate_video

    request = Service(args.endpoint, args.served_model_name or config["model"], config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with args.output.open("x", encoding="utf-8") as output:
        for run in range(1, args.runs + 1):
            agent = make_agent(config, str(args.checkpoint.resolve()), static=is_static)
            outcomes = []
            for sample in samples:
                if is_static:
                    record = evaluate_static(
                        sample, agent, request, config, args.benchmark
                    )
                else:
                    record = evaluate_video(sample, agent, request, config)
                record.update(
                    benchmark=args.benchmark,
                    model=args.model,
                    mode=args.mode,
                    run=run,
                    human_mean_ms=human_times[sample.id],
                )
                output.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
                output.flush()
                outcomes.append(
                    (
                        record["correct"],
                        record.get("spatial_correct"),
                        record["latency_ms"],
                        record["human_mean_ms"],
                    )
                )
            metrics = run_metrics(outcomes, is_static)
            results.append(metrics)
            print(json.dumps({"run": run, "tasks": len(outcomes), **metrics}))
    by_metric = {key: [row[key] for row in results] for key in results[0]}
    print(
        json.dumps(
            {
                "runs": len(results),
                "mean": {key: fmean(values) for key, values in by_metric.items()},
                "sample_variance": {
                    key: variance(values) if len(values) > 1 else None
                    for key, values in by_metric.items()
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
