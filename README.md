# LostnFound

CLIP-based lost-and-found item retrieval: fine-tuning, evaluation, and a search index/CLI.

## Large files not in this repo

The item image dataset and the fine-tuned model weights are too large for git and are hosted on Google Drive instead:

https://drive.google.com/drive/folders/1yUiYbrt4I6a04C69jCXWWe9GNdyDUSXk

Download and place into this repo before running anything:

- `cropped_items/train/`, `cropped_items/test/` — cropped training/test item JPEGs
- `retrieval_artifacts/model/model.safetensors` — fine-tuned CLIP ViT-B/32 weights

Everything else (code, metadata, embeddings, metrics, figures) is in this repo.
