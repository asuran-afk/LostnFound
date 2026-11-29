"""Search the saved CLIP inventory index with text or an image."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

BASE_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_ARTIFACTS = "/content/drive/MyDrive/lost_and_found_project/retrieval_artifacts"


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_encoder(source, device):
    source = str(source)
    model = CLIPModel.from_pretrained(source).to(device).eval()
    return model, CLIPImageProcessor.from_pretrained(source), AutoTokenizer.from_pretrained(source)


def tokenize(tokenizer, texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")


def image_vectors(model, pixels):
    pooled = model.vision_model(pixel_values=pixels).pooler_output
    return F.normalize(model.visual_projection(pooled).float(), dim=-1)


def text_vectors(model, tokens):
    pooled = model.text_model(**tokens).pooler_output
    return F.normalize(model.text_projection(pooled).float(), dim=-1)


class Retriever:
    def __init__(self, artifact_dir=DEFAULT_ARTIFACTS, device=None):
        artifact_dir = Path(artifact_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.processor, self.tokenizer = load_encoder(artifact_dir / "model", self.device)
        self.ids = json.loads((artifact_dir / "ids.json").read_text(encoding="utf-8"))
        self.embeddings = np.load(artifact_dir / "embeddings.npy", allow_pickle=False)
        if self.embeddings.shape != (len(self.ids), self.model.config.projection_dim):
            raise ValueError("Index dimensions do not match the IDs and encoder")

    def _rank(self, vector, k):
        if k < 0:
            raise ValueError("k must be nonnegative")
        scores = self.embeddings @ vector.squeeze(0).cpu().numpy()
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[index], float(scores[index])) for index in order]

    @torch.inference_mode()
    def search_by_text(self, query, k=10):
        if not query.strip():
            raise ValueError("query must contain text")
        tokens = tokenize(self.tokenizer, [query]).to(self.device)
        return self._rank(text_vectors(self.model, tokens), k)

    @torch.inference_mode()
    def search_by_image(self, path, k=10):
        pixels = self.processor(images=open_image(path), return_tensors="pt").pixel_values.to(self.device)
        return self._rank(image_vectors(self.model, pixels), k)


@lru_cache(maxsize=1)
def _retriever(directory):
    return Retriever(directory)


def search_by_text(query, k=10):
    return _retriever(os.environ.get("LOST_FOUND_ARTIFACTS", DEFAULT_ARTIFACTS)).search_by_text(query, k)


def search_by_image(path, k=10):
    return _retriever(os.environ.get("LOST_FOUND_ARTIFACTS", DEFAULT_ARTIFACTS)).search_by_image(path, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--image")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--artifacts", default=os.environ.get("LOST_FOUND_ARTIFACTS", DEFAULT_ARTIFACTS))
    args = parser.parse_args()
    retriever = Retriever(args.artifacts)
    results = retriever.search_by_text(args.text, args.k) if args.text is not None else retriever.search_by_image(args.image, args.k)
    print(json.dumps(results, indent=2))
