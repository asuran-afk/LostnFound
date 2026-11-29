"""Embed all inventory crops and save vectors in CSV order."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from search import DEFAULT_ARTIFACTS, image_vectors, load_encoder, open_image


def read_metadata(csv_path, image_root):
    rows = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
    required = {"crop_id", "split", "category_name", "crop_path", "original_image", "detailed_caption", "ocr_text"}
    if missing := required.difference(rows.columns):
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if rows.crop_id.duplicated().any() or rows.crop_id.str.strip().eq("").any():
        raise ValueError("crop_id must be unique and nonempty")
    if rows.original_image.str.strip().eq("").any():
        raise ValueError("original_image is required for grouped validation")

    root = Path(image_root)

    def resolve(value):
        path = Path(value)
        if "cropped_items" in path.parts:
            return root.joinpath(*path.parts[path.parts.index("cropped_items") + 1:])
        return path if path.is_absolute() else root / path

    rows["path"] = rows.crop_path.map(resolve)
    missing_paths = [str(path) for path in set(rows.path) if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"{len(missing_paths)} paths missing under {root}: {missing_paths[:5]}")
    rows["category_name"] = rows.category_name.str.strip()
    return rows


@torch.inference_mode()
def embed_images(model, processor, paths, device, batch_size=64, workers=2):
    def collate(batch):
        return processor(images=[open_image(path) for path in batch], return_tensors="pt").pixel_values

    loader = DataLoader(list(paths), batch_size=batch_size, num_workers=workers, collate_fn=collate,
                        pin_memory=device.type == "cuda")
    return np.concatenate([image_vectors(model, pixels.to(device, non_blocking=True)).cpu().numpy()
                           for pixels in loader])


def build_index(rows, artifact_dir, device, batch_size=64, workers=2):
    artifact_dir = Path(artifact_dir)
    model, processor, _ = load_encoder(artifact_dir / "model", device)
    vectors = embed_images(model, processor, rows.path, device, batch_size, workers)
    if vectors.shape != (len(rows), 512) or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite (N, 512) index")
    np.save(artifact_dir / "embeddings.npy", vectors, allow_pickle=False)
    (artifact_dir / "ids.json").write_text(json.dumps(rows.crop_id.tolist(), indent=2), encoding="utf-8")
    print(f"Saved an index of shape {vectors.shape} to {artifact_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_index(read_metadata(args.csv, args.image_root), args.artifacts, device, args.batch_size, args.workers)
