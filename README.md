<h1 align="center">ScreenSpot-Efficiency</h1>

<p align="center">
  <a href="https://huggingface.co/papers/2611.41659"><img src="assets/hf-paper-of-the-day.svg" alt="Hugging Face Daily Papers – #1 Paper of the Day, December 4, 2026" width="250" height="55"></a>
</p>

Evaluation code for **Time to Ground: Can GUI Grounding Match Human Efficiency?**

[Paper](https://arxiv.org/abs/2611.41659v1) · [Project page](https://dang-ai.github.io/ScreenSpot-Efficiency/) · [Dataset](https://huggingface.co/datasets/DDAI-D/ScreenSpot-Efficiency) · [Leaderboard](https://dang-ai.github.io/ScreenSpot-Efficiency/leaderboard/)

ScreenSpot-Efficiency (SS-E) contains 9,160 GUI grounding tasks from real screen recordings across 36 scenario types. Each task pairs an instruction with target geometry, timing annotations and an expert completion time. H-GATE scores grounding accuracy and latency against the expert time for each task.

## News

- **2026-12-21** · Skydive achieved **82.89% accuracy** and **59.37 H-GATE** on SS-E. [View results](#skydive-results)
- **2026-12-04** · Our paper ranked **#1** on [Hugging Face Daily Papers](https://huggingface.co/papers/date/2026-12-04).
- **2026-12-03** · We released the [ScreenSpot-Efficiency benchmark](https://huggingface.co/datasets/DDAI-D/ScreenSpot-Efficiency) and [evaluation code](https://github.com/DANG-ai/ScreenSpot-Efficiency-Code).

---

![Routine grounding and time-sensitive grounding tasks in ScreenSpot-Efficiency](assets/benchmark-overview.png)

## Setup

Clone the repository and list the supported model, mode, checkpoint and environment combinations.

```bash
git clone https://github.com/DANG-ai/ScreenSpot-Efficiency-Code.git
cd ScreenSpot-Efficiency-Code
python run_test.py --list-models
```

Use a separate Python 3.12 environment for each serving stack (Python 3.11 for `tars073`). For example, to evaluate Qwen3.5-9B on one NVIDIA H200 GPU, install its `qwen017` environment and set the path to the downloaded model weights.

```bash
python -m pip install -r environments/qwen017.txt -r requirements.txt
export CHECKPOINT=/path/to/Qwen3.5-9B
```

## Evaluate ScreenSpot-Efficiency

The runner downloads the Hugging Face test split on first use and reuses the cached Parquet shards across runs. Allow about 26 GB of disk space. To validate the sample IDs, annotations and judging rules without a GPU, install `requirements.txt` and run

```bash
python run_test.py --check-inputs
```

For an existing Hugging Face snapshot, pass `--data-dir /path/to/snapshot`, where the snapshot contains `data/test-*.parquet`.

Start the model server. Once it is ready, run the client in a second terminal with the same environment and checkpoint path.

```bash
# Server
CUDA_VISIBLE_DEVICES=0 python serve_h200.py \
  --model qwen35_9B --mode no_think --checkpoint "$CHECKPOINT"

# Client
python run_test.py --model qwen35_9B --mode no_think \
  --checkpoint "$CHECKPOINT" --output qwen35_9B_sse.jsonl
```

The client writes one JSONL record per sample and run, including the sample ID, verdict, latency in milliseconds and request trace. It reports accuracy, spatial accuracy, mean latency, H-GATE and Acc@Human. The default is five sequential runs. Use `--runs 1` for a single pass and choose a fresh output filename for each invocation.

To use a dedicated OpenAI-compatible service, set `--endpoint` to its API base URL and `--served-model-name` to its model ID. Use one active request for latency measurements. Single-point tasks finish on the first valid native point. For multi-point tasks with one point per reply, the service must preserve the trailing `<FINAL>` marker on the last point. MolmoPoint-GUI requires a service that includes `native_parse.points_rel`, `native_parse.parse_ok` and `native_parse.no_action` in each response.

### Screenshot benchmarks

For ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G or VisualWebBench, set `--benchmark` on both the server and client to `screenspot-v2`, `screenspot-pro`, `osworld-g` or `visualwebbench`. Pass the corresponding local folder containing `annotations/` and `images/` to the client with `--data-dir`. For human-referenced metrics, supply `human_mean_ms` or `human_mean` in each annotation, or pass `--human-times` with a JSON object mapping sample IDs to expert times in milliseconds.

## Skydive results

### Model comparison

| Model | Acc ↑ | Acc-S ↑ | Mean latency ↓ | Acc@Human ↑ | H-GATE ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human experts | 99.0% | 100.0% | 2.35 s | — | 66.2 |
| Qwen3.5-397B-A17B | 42.2% | 50.8% | 1.45 s | 35.9% | 43.0 |
| UI-Venus-2-9B | 33.3% | 44.7% | 1.15 s | 30.9% | 41.4 |
| Codex | 53.1% | 94.7% | 23.80 s | — | 22.8 |
| **Skydive** | **82.89%** | **86.21%** | **2.465 s** | **54.66%** | **59.37** |

### Skydive by task category

| Task category | Acc ↑ | Acc-S ↑ | Mean latency ↓ | Acc@Human ↑ | H-GATE ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Search & Selection | 96.08% | 96.52% | 1.355 s | 76.04% | 69.19 |
| Editing & Dragging | 84.84% | 84.84% | 2.390 s | 35.01% | 56.88 |
| Sequential Operations | 10.45% | 10.45% | 3.347 s | 1.36% | 20.70 |
| Visual Checks | 69.57% | 69.57% | 2.238 s | 34.00% | 49.91 |
| Event-Driven Interaction | 85.70% | 88.05% | 3.557 s | 68.09% | 61.67 |
| Collaboration & Competition | 92.20% | 94.87% | 2.412 s | 76.81% | 66.42 |
| Real-Time Gameplay | 36.78% | 84.83% | 1.652 s | 17.47% | 39.17 |
| **Overall** | **82.89%** | **86.21%** | **2.465 s** | **54.66%** | **59.37** |

## Star history

[![GitHub star history for ScreenSpot-Efficiency-Code](https://api.star-history.com/svg?repos=DANG-ai/ScreenSpot-Efficiency-Code&type=Date)](https://www.star-history.com/#DANG-ai/ScreenSpot-Efficiency-Code&Date)

## Citation

```bibtex
@misc{dang2026timegroundguigrounding,
      title={Time to Ground: Can GUI Grounding Match Human Efficiency?},
      author={Chenhao Dang and Jiahe Song and Tonghan Wang and Xiaoce Wang and Li Meng and Chuang Wang and Hengrui Kang and Zhutao Lv and Junyan Ye and Conghui He and Weijia Li},
      year={2026},
      eprint={2611.41659},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.41659},
}
```
