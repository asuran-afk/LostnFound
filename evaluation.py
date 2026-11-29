"""Held-out retrieval evaluation and qualitative examples."""

import numpy as np
import pandas as pd
import torch

from build_index import embed_images
from search import image_vectors, open_image, text_vectors, tokenize

CATEGORY = "Category prompt"
SHORT = "Caption first sentence"
FULL = "Full caption"
IMAGE = "Image category"
AUG = "Augmented image"


def rank(scores, width=10):
    return np.argsort(-scores, axis=1, kind="stable")[:, :width]


def augmented(image):
    w, h = image.size
    return image.crop((w // 20, h // 20, w - w // 20, h - h // 20))


@torch.inference_mode()
def evaluate(model, processor, tokenizer, rows, device, batch_size, workers, mode, sanity=False):
    model.eval()
    gallery = embed_images(model, processor, rows.path, device, batch_size, workers)
    output = {}
    query_specs = [
        (CATEGORY, rows.category_name.ne(""), rows.category_name.map(lambda c: f"a photo of a {c.lower()}")),
        (SHORT, rows.first_sentence.ne(""), rows.first_sentence),
        (FULL, rows.caption.ne(""), rows.caption),
    ]
    for name, mask, texts in query_specs:
        indices = np.flatnonzero(mask.to_numpy())
        if not len(indices):
            raise ValueError(f"No queries for required evaluation set: {name}")
        queries = texts.iloc[indices].tolist()
        vectors = np.concatenate([
            text_vectors(model, tokenize(tokenizer, queries[start:start + batch_size]).to(device)).cpu().numpy()
            for start in range(0, len(queries), batch_size)
        ])
        output[name] = (indices, rank(vectors @ gallery.T), queries)

    known = np.flatnonzero(rows.category_name.ne("").to_numpy())
    scores = gallery @ gallery.T
    np.fill_diagonal(scores, -np.inf)
    output[IMAGE] = (known, rank(scores[known], min(10, len(rows) - 1)), None)
    if sanity:
        vectors = []
        for start in range(0, len(rows), batch_size):
            images = [augmented(open_image(p)) for p in rows.path.iloc[start:start + batch_size]]
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            vectors.append(image_vectors(model, pixels).cpu().numpy())
        output[AUG] = (np.arange(len(rows)), rank(np.concatenate(vectors) @ gallery.T), None)
    return metrics(rows, output, mode), output


def metrics(rows, output, model):
    cats = rows.category_name.to_numpy()
    records = []
    for mode, (indices, order, _) in output.items():
        query_cats = cats[indices]
        target = order == indices[:, None]
        relevant = (cats[order] == query_cats[:, None]) & (query_cats[:, None] != "")
        strata = [("All", np.ones(len(indices), dtype=bool))]
        strata += [(cat or "(blank)", query_cats == cat) for cat in sorted(set(query_cats))]
        for label, mask in strata:
            scores = {"model": model, "query": mode, "category": label, "queries": int(mask.sum())}
            if mode == AUG:
                scores["Recall@5"] = target[mask, :5].any(axis=1).mean()
            elif mode == IMAGE:
                totals = np.array([(cats == cat).sum() - 1 for cat in query_cats[mask]])
                for k in (1, 5, 10):
                    hits = relevant[mask, :k]
                    positions = np.arange(1, hits.shape[1] + 1)
                    denominator = np.minimum(k, totals)
                    ap_sum = (hits * hits.cumsum(axis=1) / positions).sum(axis=1)
                    scores[f"P@{k}"] = (hits.sum(axis=1) / k).mean()
                    scores[f"mAP@{k}"] = np.divide(ap_sum, denominator, out=np.zeros_like(ap_sum),
                                                     where=denominator > 0).mean()
            else:
                for k in (1, 5, 10):
                    scores[f"Recall@{k}"] = target[mask, :k].any(axis=1).mean()
                known = mask & (query_cats != "")
                if known.any():
                    scores["P@10"] = (relevant[known, :10].sum(axis=1) / 10).mean()
            records.append(scores)
    return pd.DataFrame(records)


def validation_score(frame):
    overall = frame[frame.category.eq("All")].set_index("query")
    return float(np.mean([overall.loc[SHORT, "Recall@10"], overall.loc[FULL, "Recall@10"],
                          overall.loc[CATEGORY, "P@10"], overall.loc[IMAGE, "mAP@10"]]))


def confusion_matrices(rows, output, model, destination):
    cats = rows.category_name.replace("", "(blank)").to_numpy()
    for mode, (indices, order, _) in output.items():
        if mode == AUG:
            continue
        matrix = pd.crosstab(pd.Series(cats[indices], name="query category"),
                             pd.Series(cats[order[:, 0]], name="top-1 category"))
        matrix = matrix.reindex(index=sorted(set(cats[indices])), columns=sorted(set(cats)), fill_value=0)
        matrix.to_csv(destination / f"confusion_{model}_{mode.lower().replace(' ', '_')}.csv")


def qualitative(rows, output, destination, seed):
    from textwrap import fill
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    cats = rows.category_name.to_numpy()
    panels = []
    for mode, count, failures in [(SHORT, 3, 2), (FULL, 2, 1), (IMAGE, 3, 2), (AUG, 2, 1)]:
        indices, order, texts = output[mode]
        if mode == IMAGE:
            hits = cats[order[:, 0]] == cats[indices]
        else:
            hits = (order[:, :5] == indices[:, None]).any(axis=1)
        failures_pool = rng.permutation(np.flatnonzero(~hits))
        hits_pool = rng.permutation(np.flatnonzero(hits))
        selected = list(failures_pool[:failures]) + list(hits_pool[:count - failures])
        remaining = [i for i in rng.permutation(len(indices)) if i not in selected]
        selected.extend(remaining[:count - len(selected)])
        for q in selected:
            panels.append((mode, indices[q], order[q, :5], texts[q] if texts is not None else "", bool(hits[q])))

    fig, axes = plt.subplots(len(panels), 6, figsize=(18, 3.6 * len(panels)), squeeze=False)
    records = []
    for line, (mode, index, retrieved, query, hit) in enumerate(panels):
        records.append({"mode": mode, "query_crop_id": rows.iloc[index].crop_id, "query_text": query,
                        "success": hit, **{f"rank_{n}": rows.iloc[i].crop_id for n, i in enumerate(retrieved, 1)}})
        for column, i in enumerate([index, *retrieved]):
            ax = axes[line, column]
            item = rows.iloc[i]
            image = open_image(item.path)
            if column == 0 and mode == AUG:
                image = augmented(image)
            image.thumbnail((224, 224))
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if column:
                ax.set_title(f"#{column} {item.category_name or '(blank)'}\n{item.crop_id}", fontsize=8)
            else:
                status = "Hit" if hit else "Miss"
                ax.set_title(f"{mode} | {status}\n{item.crop_id}", fontsize=8)
                if query:
                    ax.set_xlabel(fill(query, 43), fontsize=7)
    fig.tight_layout()
    fig.savefig(destination / "qualitative_examples.jpg", dpi=120)
    plt.close(fig)
    pd.DataFrame(records).to_csv(destination / "qualitative_examples.csv", index=False)
