"""Read SS-E annotations and embedded videos from a Hugging Face snapshot."""

from dataclasses import dataclass
import io
import json
from pathlib import Path

from samples import FULL_SSE_SIZE, Sample


@dataclass(frozen=True)
class ParquetVideo:
    shard: Path
    group: int
    row: int

    def open(self):
        import pyarrow.parquet as pq

        with pq.ParquetFile(self.shard) as file:
            videos = file.read_row_group(self.group, columns=["video"]).column("video")
            return io.BytesIO(videos[self.row]["bytes"].as_py())


def read_hf_samples(root=None):
    import pyarrow.parquet as pq

    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(
            "DDAI-D/ScreenSpot-Efficiency", repo_type="dataset",
            allow_patterns=["data/test-*.parquet"],
        ))
    seen = set()
    for shard in sorted((root / "data").glob("test-*.parquet")):
        with pq.ParquetFile(shard) as file:
            columns = [c for c in file.schema_arrow.names if c != "video"]
            for group in range(file.num_row_groups):
                rows = file.read_row_group(group, columns=columns).to_pylist()
                for index, row in enumerate(rows):
                    sid = row["sample_id"]
                    if sid in seen or row["video_name"] != f"{sid}.mp4":
                        raise ValueError(f"Inconsistent SS-E sample {sid!r} in {shard.name}")
                    seen.add(sid)
                    row["grounding_points"] = json.loads(row.pop("grounding_points_json"))
                    for key in ("start_time", "end_time"):
                        values = row[key]
                        if len(values) == 1:
                            row[key] = values[0]
                    image = row.pop("reference_image")
                    row["reference_bytes"] = image["bytes"] if image else None
                    yield Sample(sid, ParquetVideo(shard, group, index), row)
    if seen != {f"{i:04}" for i in range(1, FULL_SSE_SIZE + 1)}:
        raise ValueError(f"Incomplete HF test split: found {len(seen)} IDs in {root}/data")
