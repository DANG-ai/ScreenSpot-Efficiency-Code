"""Read the samples present in the selected dataset directory."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
import json
from pathlib import Path

if TYPE_CHECKING:
    from hf_samples import ParquetVideo

FULL_SSE_SIZE = 9160
STATIC = ("screenspot-v2", "screenspot-pro", "osworld-g", "visualwebbench")


@dataclass(frozen=True)
class Sample:
    id: str
    media: "Path | ParquetVideo"
    annotation: dict


def _media(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Media file {name!r} is missing from {root}")
    return path


def read_samples(root, benchmark):
    annotations = sorted((root / "annotations").rglob("*.json"))
    if not annotations:
        raise ValueError(f"No annotation JSON files in {root / 'annotations'}")
    seen = set()
    for path in annotations:
        data = json.loads(path.read_text())
        rows = data if isinstance(data, list) else [data]
        for n, annotation in enumerate(rows):
            if not isinstance(annotation, dict):
                raise ValueError(f"Expected an annotation object in {path}")
            if benchmark == "sse":
                raw_id = annotation.get("sample_id", path.stem)
                if not str(raw_id).isdigit():
                    raise ValueError(f"Invalid SS-E sample ID in {path}")
                sid = str(raw_id).zfill(4)
                media_dir = root / "videos"
                name = annotation.get("video_name") or f"{sid}.mp4"
            else:
                sid = str(
                    annotation.get(
                        "sample_id", annotation.get("id", f"{path.stem}:{n}")
                    )
                )
                media_dir = root / "images"
                name = next(
                    (
                        annotation[key]
                        for key in (
                            "image",
                            "image_name",
                            "img_filename",
                            "image_path",
                            "screenshot",
                            "img_path",
                            "filename",
                        )
                        if isinstance(annotation.get(key), str) and annotation[key]
                    ),
                    None,
                )
                if name is None:
                    raise ValueError(f"Missing screenshot filename in {path}")
            if sid in seen:
                raise ValueError(f"Duplicate sample ID {sid!r} in {path}")
            seen.add(sid)
            yield Sample(
                sid,
                _media(media_dir, Path(name).name if benchmark == "sse" else name),
                annotation,
            )
