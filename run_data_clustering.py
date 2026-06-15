import csv
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data_clustering"
ROWS_API = "https://datasets-server.huggingface.co/rows"
RANDOM_SEED = 20260603


SOURCES = [
    {
        "name": "fineweb_edu",
        "dataset": "HuggingFaceTB/smollm-corpus",
        "config": "fineweb-edu-dedup",
        "split": "train",
        "total": 190_168_005,
        "target": 300,
        "text_fields": ["text"],
        "label_fields": [],
    },
    {
        "name": "cosmopedia",
        "dataset": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "split": "train",
        "total": 39_134_000,
        "target": 300,
        "text_fields": ["text"],
        "label_fields": ["audience", "format", "seed_data"],
    },
    {
        "name": "open_web_math",
        "dataset": "open-web-math/open-web-math",
        "config": "default",
        "split": "train",
        "total": 6_315_233,
        "target": 260,
        "text_fields": ["text"],
        "label_fields": [],
    },
    {
        "name": "wikipedia",
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "total": 6_407_814,
        "target": 260,
        "text_fields": ["title", "text"],
        "label_fields": ["title"],
    },
    {
        "name": "python_code",
        "dataset": "codeparrot/codeparrot-clean",
        "config": "default",
        "split": "train",
        "total": 477_028,
        "target": 260,
        "text_fields": ["path", "content"],
        "label_fields": ["repo_name", "path", "license"],
    },
    {
        "name": "gsm8k_math_qa",
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "total": 7_473,
        "target": 180,
        "text_fields": ["question", "answer"],
        "label_fields": [],
    },
]


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
    "your",
}


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{1,}|[0-9]+")


def stable_hash(text):
    return int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16)


def rows_url(source, offset, length):
    params = {
        "dataset": source["dataset"],
        "config": source["config"],
        "split": source["split"],
        "offset": offset,
        "length": length,
    }
    return ROWS_API + "?" + urllib.parse.urlencode(params)


def fetch_rows(source, offset, length, max_retries=4):
    url = rows_url(source, offset, length)
    last_error = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.load(response)
            return [item["row"] for item in payload.get("rows", [])]
        except Exception as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {source['name']} offset={offset}: {last_error}")


def get_text(row, text_fields):
    parts = []
    for field in text_fields:
        value = row.get(field)
        if value is not None:
            parts.append(str(value))
    return "\n".join(parts).strip()


def get_metadata(row, fields):
    return {field: row.get(field) for field in fields if field in row}


def collect_samples():
    rng = random.Random(RANDOM_SEED)
    samples = []
    for source in SOURCES:
        page_size = 50
        attempts = 0
        seen_offsets = set()
        while len([s for s in samples if s["source"] == source["name"]]) < source["target"]:
            attempts += 1
            if attempts > 80:
                break
            max_offset = max(0, source["total"] - page_size - 1)
            offset = rng.randint(0, max_offset)
            offset = (offset // page_size) * page_size
            if offset in seen_offsets:
                continue
            seen_offsets.add(offset)
            rows = fetch_rows(source, offset, page_size)
            for row_idx, row in enumerate(rows):
                text = get_text(row, source["text_fields"])
                compact_len = len(text.strip())
                if compact_len < 300:
                    continue
                source_count = len([s for s in samples if s["source"] == source["name"]])
                if source_count >= source["target"]:
                    break
                sample_id = f"{source['name']}:{offset + row_idx}"
                samples.append(
                    {
                        "id": sample_id,
                        "source": source["name"],
                        "dataset": source["dataset"],
                        "config": source["config"],
                        "offset": offset + row_idx,
                        "metadata": get_metadata(row, source["label_fields"]),
                        "text": text,
                        "char_len": compact_len,
                    }
                )
        print(f"{source['name']}: collected {len([s for s in samples if s['source'] == source['name']])}")
    rng.shuffle(samples)
    return samples


def tokenize(text, max_tokens=1400):
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    clean = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        if len(token) > 32:
            continue
        clean.append(token)
        if len(clean) >= max_tokens:
            break
    terms = list(clean)
    for i in range(len(clean) - 1):
        terms.append(clean[i] + "__" + clean[i + 1])
    return terms


def build_tfidf(samples, max_features=7000, min_df=4, max_df_ratio=0.82):
    tokenized = [tokenize(sample["text"]) for sample in samples]
    doc_freq = Counter()
    for terms in tokenized:
        doc_freq.update(set(terms))
    n_docs = len(samples)
    candidates = [
        (term, df)
        for term, df in doc_freq.items()
        if df >= min_df and df <= max_df_ratio * n_docs
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    vocab = {term: idx for idx, (term, _) in enumerate(candidates[:max_features])}
    idf = np.ones(len(vocab), dtype=np.float32)
    for term, idx in vocab.items():
        idf[idx] = math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0

    x = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_idx, terms in enumerate(tokenized):
        counts = Counter(term for term in terms if term in vocab)
        for term, count in counts.items():
            x[row_idx, vocab[term]] = math.log1p(count) * idf[vocab[term]]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x = x / norms
    inv_vocab = {idx: term for term, idx in vocab.items()}
    return x, vocab, inv_vocab


def kmeans_pp_init(x, k, rng):
    n = x.shape[0]
    centers = [rng.randrange(n)]
    closest = np.sum((x - x[centers[0]]) ** 2, axis=1)
    for _ in range(1, k):
        probs = closest / max(float(closest.sum()), 1e-12)
        next_idx = int(rng.choices(range(n), weights=probs, k=1)[0])
        centers.append(next_idx)
        dist = np.sum((x - x[next_idx]) ** 2, axis=1)
        closest = np.minimum(closest, dist)
    return x[centers].copy()


def run_kmeans(x, k, n_init=6, max_iter=45):
    rng = random.Random(RANDOM_SEED + k)
    best = None
    for _ in range(n_init):
        centers = kmeans_pp_init(x, k, rng)
        labels = None
        for _ in range(max_iter):
            distances = (
                np.sum(x * x, axis=1, keepdims=True)
                - 2.0 * x @ centers.T
                + np.sum(centers * centers, axis=1)
            )
            new_labels = np.argmin(distances, axis=1)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for cluster_id in range(k):
                mask = labels == cluster_id
                if np.any(mask):
                    centers[cluster_id] = x[mask].mean(axis=0)
                else:
                    centers[cluster_id] = x[rng.randrange(x.shape[0])]
            norms = np.linalg.norm(centers, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            centers = centers / norms
        inertia = float(np.sum((x - centers[labels]) ** 2))
        if best is None or inertia < best["inertia"]:
            best = {"labels": labels.copy(), "centers": centers.copy(), "inertia": inertia}
    return best


def contingency(labels, gold):
    table = defaultdict(Counter)
    for pred, true in zip(labels, gold):
        table[int(pred)][true] += 1
    return table


def purity(labels, gold):
    table = contingency(labels, gold)
    total = len(gold)
    return sum(max(counter.values()) for counter in table.values()) / total


def nmi(labels, gold):
    n = len(gold)
    pred_counts = Counter(int(label) for label in labels)
    gold_counts = Counter(gold)
    joint = Counter((int(label), true) for label, true in zip(labels, gold))
    mi = 0.0
    for (pred, true), count in joint.items():
        mi += (count / n) * math.log((count * n) / (pred_counts[pred] * gold_counts[true]) + 1e-12)
    h_pred = -sum((count / n) * math.log(count / n) for count in pred_counts.values())
    h_gold = -sum((count / n) * math.log(count / n) for count in gold_counts.values())
    denom = math.sqrt(h_pred * h_gold)
    return mi / denom if denom > 0 else 0.0


def entropy(counter):
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counter.values())


def top_terms_for_cluster(x, labels, inv_vocab, cluster_id, n_terms=18):
    mask = labels == cluster_id
    if not np.any(mask):
        return []
    centroid = x[mask].mean(axis=0)
    top_idx = np.argsort(centroid)[::-1][: n_terms * 2]
    terms = []
    for idx in top_idx:
        term = inv_vocab.get(int(idx), "")
        if term and term not in terms:
            terms.append(term)
        if len(terms) >= n_terms:
            break
    return terms


def label_for_sample(sample):
    source = sample["source"]
    metadata = sample.get("metadata") or {}
    if source == "cosmopedia":
        fmt = metadata.get("format") or "unknown_format"
        seed = metadata.get("seed_data") or "unknown_seed"
        return f"{source}:{fmt}:{seed}"
    if source == "python_code":
        path = str(metadata.get("path", ""))
        suffix = path.rsplit(".", 1)[-1] if "." in path else "no_suffix"
        return f"{source}:{suffix}"
    return source


def write_outputs(samples, x, inv_vocab, results):
    OUT_DIR.mkdir(exist_ok=True)
    source_labels = [sample["source"] for sample in samples]
    fine_labels = [label_for_sample(sample) for sample in samples]

    metrics = []
    for k, result in results.items():
        labels = result["labels"]
        metrics.append(
            {
                "k": k,
                "inertia": result["inertia"],
                "source_purity": purity(labels, source_labels),
                "source_nmi": nmi(labels, source_labels),
                "fine_purity": purity(labels, fine_labels),
                "fine_nmi": nmi(labels, fine_labels),
            }
        )

    main_k = sorted(results.keys())[len(results) // 2]
    main_labels = results[main_k]["labels"]

    samples_path = OUT_DIR / "clustered_samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as f:
        for idx, sample in enumerate(samples):
            record = dict(sample)
            for k, result in results.items():
                record[f"cluster_k{k}"] = int(result["labels"][idx])
            record["text_preview"] = " ".join(record["text"].split())[:500]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    csv_path = OUT_DIR / "cluster_assignments.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "id",
            "source",
            "dataset",
            "config",
            "offset",
            "fine_label",
            "char_len",
        ] + [f"cluster_k{k}" for k in results] + ["preview"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, sample in enumerate(samples):
            row = {
                "id": sample["id"],
                "source": sample["source"],
                "dataset": sample["dataset"],
                "config": sample["config"],
                "offset": sample["offset"],
                "fine_label": fine_labels[idx],
                "char_len": sample["char_len"],
                "preview": " ".join(sample["text"].split())[:220],
            }
            for k, result in results.items():
                row[f"cluster_k{k}"] = int(result["labels"][idx])
            writer.writerow(row)

    report_path = OUT_DIR / "cluster_report.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("# Data Clustering Report\n\n")
        f.write(f"Generated with seed `{RANDOM_SEED}`.\n\n")
        f.write("## Sources\n\n")
        source_counts = Counter(source_labels)
        for source in SOURCES:
            f.write(
                f"- `{source['name']}`: {source_counts[source['name']]} samples from "
                f"`{source['dataset']}` / `{source['config']}`.\n"
            )

        f.write("\n## Metrics\n\n")
        f.write("| k | inertia | source purity | source NMI | fine purity | fine NMI |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for item in metrics:
            f.write(
                f"| {item['k']} | {item['inertia']:.2f} | {item['source_purity']:.3f} | "
                f"{item['source_nmi']:.3f} | {item['fine_purity']:.3f} | {item['fine_nmi']:.3f} |\n"
            )

        f.write(f"\n## Cluster Summary For k={main_k}\n\n")
        table = contingency(main_labels, source_labels)
        for cluster_id in sorted(table):
            indices = np.where(main_labels == cluster_id)[0]
            source_counter = table[cluster_id]
            fine_counter = Counter(fine_labels[i] for i in indices)
            length_values = [samples[i]["char_len"] for i in indices]
            f.write(f"### Cluster {cluster_id}\n\n")
            f.write(f"- size: {len(indices)}\n")
            f.write(f"- avg chars: {sum(length_values) / max(len(length_values), 1):.0f}\n")
            f.write(f"- source entropy: {entropy(source_counter):.2f}\n")
            f.write(
                "- top sources: "
                + ", ".join(f"`{label}` {count}" for label, count in source_counter.most_common(5))
                + "\n"
            )
            f.write(
                "- top fine labels: "
                + ", ".join(f"`{label}` {count}" for label, count in fine_counter.most_common(5))
                + "\n"
            )
            f.write(
                "- top terms: "
                + ", ".join(f"`{term}`" for term in top_terms_for_cluster(x, main_labels, inv_vocab, cluster_id))
                + "\n\n"
            )

        f.write("## Interpretation Notes\n\n")
        f.write(
            "- `source purity` checks whether unsupervised clusters recover broad data sources "
            "such as code, math, wiki, web, and synthetic educational text.\n"
        )
        f.write(
            "- `fine labels` are metadata-derived validation labels, not training labels; "
            "they should be used to diagnose clustering, not as supervised routing targets.\n"
        )
        f.write(
            "- For the MoE proposal, use cluster assignments as document/segment latent classes. "
            "Do not turn them into hard expert pools.\n"
        )

    meta_path = OUT_DIR / "run_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": RANDOM_SEED,
                "num_samples": len(samples),
                "sources": SOURCES,
                "metrics": metrics,
                "main_k": main_k,
                "outputs": {
                    "samples": str(samples_path),
                    "assignments": str(csv_path),
                    "report": str(report_path),
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return report_path, csv_path, samples_path


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    samples = collect_samples()
    print(f"total samples: {len(samples)}")
    if len(samples) < 100:
        raise RuntimeError("too few samples collected")
    x, _vocab, inv_vocab = build_tfidf(samples)
    print(f"tfidf shape: {x.shape}")
    results = {}
    for k in [6, 8, 12, 16]:
        print(f"running kmeans k={k}")
        results[k] = run_kmeans(x, k)
    report_path, csv_path, samples_path = write_outputs(samples, x, inv_vocab, results)
    print(f"report: {report_path}")
    print(f"assignments: {csv_path}")
    print(f"samples: {samples_path}")


if __name__ == "__main__":
    main()
