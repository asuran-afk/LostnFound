"""Fine-tune and evaluate CLIP retrieval on a single Colab GPU."""

import argparse
import importlib.metadata
import json
import platform
import random
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from build_index import build_index, read_metadata
from evaluation import AUG, FULL, IMAGE, confusion_matrices, evaluate, qualitative, validation_score
from search import BASE_MODEL, DEFAULT_ARTIFACTS, image_vectors, load_encoder, open_image, text_vectors, tokenize


def prepare_rows(args):
    rows = read_metadata(args.csv, args.image_root)
    if set(rows.split) != {"train", "test"}:
        raise ValueError("Expected the supplied train and test splits")
    rows["caption"] = rows.detailed_caption.str.replace(r"\s+", " ", regex=True).str.strip()
    rows["first_sentence"] = rows.caption.map(lambda s: re.split(r"(?<=[.!?])\s+", s, maxsplit=1)[0])
    return rows


def inspect_blanks(rows, out, seed):
    from textwrap import fill
    import matplotlib.pyplot as plt

    print(pd.crosstab(rows.split, rows.category_name.replace("", "(blank)")).to_string(), flush=True)
    blanks = rows[rows.split.eq("train") & rows.category_name.eq("")]
    if blanks.empty:
        return
    sample = blanks.sample(min(6, len(blanks)), random_state=seed)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, sample.itertuples()):
        image = open_image(row.path)
        image.thumbnail((224, 224))
        ax.imshow(image)
        ax.set_title(f"{row.crop_id}\n{fill(row.first_sentence, 42)}\n{fill(row.ocr_text[:80], 42)}",
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "blank_category_samples.jpg", dpi=110)
    plt.close(fig)
    sample[["crop_id", "category_name", "detailed_caption", "ocr_text", "crop_path"]].to_csv(
        out / "blank_category_samples.csv", index=False)


def grouped_validation(rows, seed):
    source = rows[rows.split.eq("train")].reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    expected = source.category_name.value_counts(normalize=True)

    def error(fold):
        val = source.iloc[fold[1]]
        balance = val.category_name.value_counts(normalize=True).reindex(expected.index, fill_value=0)
        return abs(len(val) / len(source) - 0.125) + (balance - expected).abs().sum()

    fit_indices, val_indices = min(
        splitter.split(source, source.category_name, groups=source.original_image), key=error)
    fit = source.iloc[fit_indices].reset_index(drop=True)
    val = source.iloc[val_indices].reset_index(drop=True)
    if not set(fit.original_image).isdisjoint(val.original_image):
        raise ValueError("An original_image appeared in both fit and validation")
    return fit, val


def cleaned_ocr(text):
    words = re.findall(r"[^\W_]+(?:[-./][^\W_]+)*", text[:500])
    unique = dict.fromkeys(word for word in words if 1 < len(word) <= 32)
    cleaned = " ".join(list(unique)[:10])
    return cleaned[:81].rsplit(" ", 1)[0] if len(cleaned) > 80 else cleaned


class QueryPairs(Dataset):
    def __init__(self, rows, processor):
        self.rows = rows
        self.crop = transforms.RandomResizedCrop(processor.crop_size["height"], scale=(0.86, 1.0),
                                                 ratio=(0.88, 1.14),
                                                 interpolation=transforms.InterpolationMode.BICUBIC)
        self.jitter = transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06)
        self.flip = transforms.RandomHorizontalFlip()
        self.tensor = transforms.Compose([transforms.ToTensor(),
                                          transforms.Normalize(processor.image_mean, processor.image_std)])
        self.options = []
        for row in rows.itertuples():
            noun = row.category_name.lower() or "found item"
            ocr = cleaned_ocr(row.ocr_text)
            options = [f"a photo of a {noun}", row.first_sentence, row.caption, f"{noun} {ocr}" if ocr else ""]
            self.options.append([text for text in options if text])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image = self.jitter(self.crop(open_image(row.path)))
        if row.category_name == "Umbrella" and not row.ocr_text.strip():
            image = self.flip(image)
        return self.tensor(image), random.choice(self.options[index]), row.category_name


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def partial_parameters(model, layers):
    model.requires_grad_(False)
    for tower in (model.vision_model, model.text_model):
        for layer in tower.encoder.layers[-layers:]:
            layer.requires_grad_(True)
    for layer in (model.visual_projection, model.text_projection,
                  model.vision_model.post_layernorm, model.text_model.final_layer_norm):
        layer.requires_grad_(True)
    model.logit_scale.requires_grad_(True)


def contrastive_loss(logits, categories, texts, multi):
    paired = torch.arange(len(logits), device=logits.device)
    if not multi:
        return (F.cross_entropy(logits, paired) + F.cross_entropy(logits.T, paired)) / 2
    positives = torch.tensor([[bool(c and c == other) or t == other_text
                               for other, other_text in zip(categories, texts)]
                              for c, t in zip(categories, texts)],
                             device=logits.device, dtype=torch.float32)
    positives.fill_diagonal_(0)
    counts = positives.sum(dim=1, keepdim=True)
    targets = 0.25 * positives / counts.clamp_min(1)
    targets[paired, paired] = torch.where(counts.squeeze(1) > 0, 0.75, 1.0)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2


def assess(model, processor, tokenizer, rows, args, device, name, sanity=False):
    return evaluate(model, processor, tokenizer, rows, device, args.eval_batch_size,
                    args.workers, name, sanity=sanity)


def train_candidate(name, source, full, multi, epochs, lr, fit, val, args, device, work):
    seed_all(args.seed)
    model, processor, tokenizer = load_encoder(source, device)
    if not full:
        partial_parameters(model, args.unfrozen_layers)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.01)
    dataset = QueryPairs(fit, processor)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=torch.Generator().manual_seed(args.seed), pin_memory=True,
                        persistent_workers=args.workers > 0)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    checkpoint = work / name
    best_score = -np.inf
    history = []
    stale = 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        for pixels, texts, categories in loader:
            optimizer.zero_grad(set_to_none=True)
            pixels = pixels.to(device, non_blocking=True)
            tokens = tokenize(tokenizer, list(texts)).to(device)
            with torch.autocast("cuda", dtype=dtype):
                images = image_vectors(model, pixels)
                queries = text_vectors(model, tokens)
            scale = model.logit_scale.clamp(max=4.605170186).exp()
            loss = contrastive_loss(scale * (images @ queries.T), categories, texts, multi)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.detach().item() * len(texts)

        val_metrics, _ = assess(model, processor, tokenizer, val, args, device, name)
        score = validation_score(val_metrics)
        epoch_loss = loss_total / len(dataset)
        history.append({"model": name, "epoch": epoch, "loss": epoch_loss, "selection_score": score})
        print(f"{name} epoch {epoch}: loss={epoch_loss:.4f}, validation={score:.4f}", flush=True)
        if score > best_score + 1e-6:
            best_score, best_metrics, stale = score, val_metrics.assign(epoch=epoch), 0
            model.save_pretrained(checkpoint, safe_serialization=True)
            processor.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    return best_score, checkpoint, best_metrics, history


def write_summary(metrics, validation, winner, overlap, out):
    def table(frame):
        return frame.astype(object).where(frame.notna(), "—").to_markdown(index=False, floatfmt=".3f")

    overall = metrics[metrics.category.eq("All")].drop(columns="category")
    full = overall[overall["query"].eq(FULL)].set_index("model")["Recall@10"]
    image = overall[overall["query"].eq(IMAGE)].set_index("model")["mAP@10"]
    sanity = overall[overall["query"].eq(AUG)].set_index("model")["Recall@5"]
    caption_change = (full[winner] - full["zero_shot"]) * 100
    image_change = (image[winner] - image["zero_shot"]) * 100
    summary = (
        f"Validation selected **{winner}**. On the held-out gallery, fine-tuning changed full-caption "
        f"Recall@10 by {caption_change:+.1f} percentage points from a zero-shot baseline of "
        f"{full['zero_shot']:.1%}. Image category mAP@10 changed by {image_change:+.1f} points from "
        f"{image['zero_shot']:.1%}. The fine-tuned model found the original crop in the top five "
        f"for {sanity[winner]:.1%} of augmented queries."
    )
    limitations = [
        "Generated captions can be generic or wrong and are imperfect proxies for real user queries.",
        "An identical category prompt has many paired targets. Exact-crop Recall@K for these prompts measures recovery under that ambiguity. P@10 measures category relevance.",
        "Image relevance is category-only. Several crops can share a source photo, and the augmented-view check measures near-duplicate retrieval.",
        "Blank labels are concentrated in test. Every crop stays in the gallery, unknown query labels are omitted from category metrics, and unknown retrieved labels count as category misses.",
        "OCR strings may be noisy or truncated. OCR contributes through the training text variants.",
    ]
    if overlap:
        limitations.append(f"The supplied train and test sets share {overlap} original_image values, which may inflate test scores.")
    report = ["# Lost-and-found retrieval results", "## Test comparison", table(overall), summary,
              "## Metrics by query category", table(metrics[metrics.category.ne("All")]),
              "## Validation model comparison",
              "The selection score is the mean of first-sentence and full-caption Recall@10, category-prompt P@10, and image category mAP@10.",
              table(pd.DataFrame(validation)),
              "## Limitations", "\n".join(f"- {item}" for item in limitations)]
    (out / "results.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


def main(args):
    out = Path(args.artifacts)
    out.mkdir(parents=True, exist_ok=True)
    rows = prepare_rows(args)
    if args.inspect_only:
        inspect_blanks(rows, out, args.seed)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab before training")

    seed_all(args.seed)
    device = torch.device("cuda")
    fit, val = grouped_validation(rows, args.seed)
    grouped = pd.concat([fit[["crop_id", "original_image"]].assign(role="fit"),
                         val[["crop_id", "original_image"]].assign(role="validation")])
    grouped.to_csv(out / "validation_split.csv", index=False)
    print(f"Fit: {len(fit)} | Validation: {len(val)} | GPU: {torch.cuda.get_device_name()}", flush=True)
    packages = ("torch", "torchvision", "transformers", "numpy", "pandas", "Pillow", "scikit-learn",
                "matplotlib", "tabulate", "safetensors", "tokenizers")
    run = {"python": platform.python_version(), "packages": {p: importlib.metadata.version(p) for p in packages},
           "gpu": torch.cuda.get_device_name(), "torch_cuda": torch.version.cuda, "args": vars(args)}
    (out / "run_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="lost_found_") as directory:
        work = Path(directory)
        model, processor, tokenizer = load_encoder(BASE_MODEL, device)
        zero, _ = assess(model, processor, tokenizer, val, args, device, "zero_shot")
        print(f"zero_shot validation={validation_score(zero):.4f}", flush=True)
        del model
        plain = train_candidate("partial_infonce", BASE_MODEL, False, False, args.epochs, 1e-5,
                                fit, val, args, device, work)
        multi = train_candidate("partial_multi_positive", BASE_MODEL, False, True, args.epochs, 1e-5,
                                fit, val, args, device, work)
        partial = max((plain, multi), key=lambda candidate: candidate[0])
        full = train_candidate("full_fine_tune", partial[1], True, partial is multi, args.full_epochs, 5e-6,
                               fit, val, args, device, work)
        best = max((plain, multi, full), key=lambda candidate: candidate[0])
        winner = best[1].name
        validation = [{"model": "zero_shot", "selection_score": validation_score(zero), "epoch": 0}]
        validation += [{"model": path.name, "selection_score": score, "epoch": int(frame.epoch.iloc[0])}
                       for score, path, frame, _ in (plain, multi, full)]
        pd.concat([zero, plain[2], multi[2], full[2]], ignore_index=True).to_csv(
            out / "validation_metrics.csv", index=False)
        pd.DataFrame(plain[3] + multi[3] + full[3]).to_csv(out / "training_history.csv", index=False)
        shutil.copytree(best[1], out / "model", dirs_exist_ok=True)
        run.update({"selected_model": winner, "full_fine_tune_initialized_from": partial[1].name})
        (out / "run_config.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    print(f"Selected {winner} on validation. Starting held-out test evaluation.", flush=True)
    test = rows[rows.split.eq("test")].reset_index(drop=True)
    overlap = len(set(test.original_image) & set(grouped.original_image))
    print(f"Supplied train/test group overlap: {overlap}", flush=True)
    test_metrics = []
    for name, source in [("zero_shot", BASE_MODEL), (winner, out / "model")]:
        model, processor, tokenizer = load_encoder(source, device)
        metrics, output = assess(model, processor, tokenizer, test, args, device, name, sanity=True)
        test_metrics.append(metrics)
        confusion_matrices(test, output, name, out)
        if name == winner:
            qualitative(test, output, out, args.seed)
        del model
    metrics = pd.concat(test_metrics, ignore_index=True)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    write_summary(metrics, validation, winner, overlap, out)
    build_index(rows, out, device, args.eval_batch_size, args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--full-epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--unfrozen-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.unfrozen_layers <= 12:
        parser.error("--unfrozen-layers must be between 1 and 12")
    if min(args.epochs, args.full_epochs, args.patience, args.batch_size, args.eval_batch_size) < 1:
        parser.error("Epoch counts, patience, and batch sizes must be positive")
    main(args)
