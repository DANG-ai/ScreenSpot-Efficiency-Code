# ScreenSpot-Efficiency

Evaluation code for **Time to Ground: Can GUI Grounding Match Human Efficiency?**

[Paper](https://arxiv.org/abs/2611.41659v1) · [Project page](https://dang-ai.github.io/ScreenSpot-Efficiency/) · [Dataset](https://huggingface.co/datasets/DDAI-D/ScreenSpot-Efficiency) · [Leaderboard](https://dang-ai.github.io/ScreenSpot-Efficiency/leaderboard/)

ScreenSpot-Efficiency (SS-E) contains 9,160 GUI grounding tasks from real screen recordings across 36 scenario types. Each task pairs an instruction with target geometry, timing annotations and an expert completion time. H-GATE scores grounding accuracy and latency against the expert time for each task.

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

To use a dedicated OpenAI-compatible service, set `--endpoint` to its API base URL and `--served-model-name` to its model ID. Use one active request for latency measurements. The service must preserve any trailing `<FINAL>` marker emitted by the model. MolmoPoint-GUI requires a service that includes `native_parse.points_rel`, `native_parse.parse_ok` and `native_parse.no_action` in each response.

### Screenshot benchmarks

For ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G or VisualWebBench, set `--benchmark` on both the server and client to `screenspot-v2`, `screenspot-pro`, `osworld-g` or `visualwebbench`. Pass the corresponding local folder containing `annotations/` and `images/` to the client with `--data-dir`. For human-referenced metrics, supply `human_mean_ms` or `human_mean` in each annotation, or pass `--human-times` with a JSON object mapping sample IDs to expert times in milliseconds.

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
