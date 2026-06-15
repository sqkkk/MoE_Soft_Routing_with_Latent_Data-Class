import csv
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "data_clustering_vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

import zstandard as zstd


DATASET = "WebOrganizer/Corpus-200B"
REVISION = "main"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
API_TREE = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}"

OUT_DIR = ROOT / "data_clustering" / "weborganizer"
RAW_DIR = OUT_DIR / "raw"
RANDOM_SEED = 20260603
NUM_SHARDS = 3
MAX_DOCS_PER_SHARD = 900
MIN_CHARS = 350


STOPWORDS = {
    "a",
    "about",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "for",
    "from",
    "has",
    "have",
    "he",
    "in",
    "is",
    "it",
    "its",
    "not",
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


def get_json(url, timeout=90):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def tree(folder):
    return get_json(f"{API_TREE}/{folder}")


def stem_for_path(path):
    name = Path(path).name
    name = name.replace(".jsonl.zst", "")
    name = name.replace("__choice.npy", "")
    name = name.replace(".npy", "")
    return name


def select_shards():
    docs = {stem_for_path(item["path"]): item["path"] for item in tree("documents")}
    topics = {stem_for_path(item["path"]): item["path"] for item in tree("domains_topics")}
    formats = {stem_for_path(item["path"]): item["path"] for item in tree("domains_formats")}
    clusters = {stem_for_path(item["path"]): item["path"] for item in tree("domains_clusters-k24")}
    tokens = {stem_for_path(item["path"]): item["path"] for item in tree("tokens")}

    common = sorted(set(docs) & set(topics) & set(formats) & set(clusters) & set(tokens))
    selected = common[:NUM_SHARDS]
    if not selected:
        raise RuntimeError("no WebOrganizer shard has all required annotation files")
    return [
        {
            "stem": stem,
            "documents": docs[stem],
            "topics": topics[stem],
            "formats": formats[stem],
            "clusters_k24": clusters[stem],
            "tokens": tokens[stem],
        }
        for stem in selected
    ]


def download_file(remote_path):
    local_path = RAW_DIR / remote_path
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{remote_path}?download=true"
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    print(f"downloading {remote_path}")
    with urllib.request.urlopen(url, timeout=300) as response, tmp_path.open("wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"  {downloaded / total:5.1%}", end="\r")
    tmp_path.replace(local_path)
    print(f"  saved {local_path.name} ({local_path.stat().st_size / 1024 / 1024:.1f} MB)")
    return local_path


def load_array(path):
    return np.load(path, allow_pickle=False)


def stratified_indices(labels, max_docs, rng):
    by_label = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[int(label)].append(idx)
    selected = []
    per_label = max(1, math.ceil(max_docs / max(len(by_label), 1)))
    for label in sorted(by_label):
        indices = by_label[label]
        rng.shuffle(indices)
        selected.extend(indices[:per_label])
    if len(selected) > max_docs:
        rng.shuffle(selected)
        selected = selected[:max_docs]
    return set(selected)


def iter_zst_jsonl(path):
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as compressed:
        with dctx.stream_reader(compressed) as reader:
            buffer = b""
            while True:
                chunk = reader.read(1024 * 1024)
                if not chunk:
                    break
                buffer += chunk
                while True:
                    pos = buffer.find(b"\n")
                    if pos < 0:
                        break
                    line = buffer[:pos]
                    buffer = buffer[pos + 1 :]
                    if line.strip():
                        yield json.loads(line)
            if buffer.strip():
                yield json.loads(buffer)


def collect_samples(shards):
    rng = random.Random(RANDOM_SEED)
    samples = []
    for shard in shards:
        paths = {key: download_file(value) for key, value in shard.items() if key != "stem"}
        topics = load_array(paths["topics"])
        formats = load_array(paths["formats"])
        clusters = load_array(paths["clusters_k24"])
        tokens = load_array(paths["tokens"])
        selected = stratified_indices(topics, MAX_DOCS_PER_SHARD, rng)
        kept = 0
        for idx, row in enumerate(iter_zst_jsonl(paths["documents"])):
            if idx not in selected:
                continue
            text = str(row.get("text") or "").strip()
            if len(text) < MIN_CHARS:
                continue
            if idx >= len(topics):
                break
            samples.append(
                {
                    "id": f"{shard['stem']}:{idx}",
                    "shard": shard["stem"],
                    "row_index": idx,
                    "url": row.get("url"),
                    "text": text,
                    "char_len": len(text),
                    "previous_word_count": row.get("previous_word_count"),
                    "language_id": row.get("language_id_whole_page_fasttext"),
                    "official_topic": int(topics[idx]),
                    "official_format": int(formats[idx]),
                    "official_k24": int(clusters[idx]),
                    "token_count": int(tokens[idx]),
                }
            )
            kept += 1
        print(f"{shard['stem']}: selected {kept} docs from {len(topics)} annotations")
    rng.shuffle(samples)
    return samples


def tokenize(text, max_tokens=1400):
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    clean = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        if len(token) > 36:
            continue
        clean.append(token)
        if len(clean) >= max_tokens:
            break
    terms = list(clean)
    for i in range(len(clean) - 1):
        terms.append(clean[i] + "__" + clean[i + 1])
    return terms


def build_tfidf(samples, max_features=8500, min_df=4, max_df_ratio=0.82):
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
    vocab = {term: idx for idx, (term, _df) in enumerate(candidates[:max_features])}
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
    return x, inv_vocab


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


def run_kmeans(x, k, n_init=6, max_iter=50):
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
        table[int(pred)][int(true)] += 1
    return table


def purity(labels, gold):
    table = contingency(labels, gold)
    return sum(max(counter.values()) for counter in table.values()) / len(gold)


def nmi(labels, gold):
    n = len(gold)
    pred_counts = Counter(int(label) for label in labels)
    gold_counts = Counter(int(label) for label in gold)
    joint = Counter((int(pred), int(true)) for pred, true in zip(labels, gold))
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
    top_idx = np.argsort(centroid)[::-1][: n_terms * 3]
    terms = []
    for idx in top_idx:
        term = inv_vocab.get(int(idx), "")
        if term and term not in terms:
            terms.append(term)
        if len(terms) >= n_terms:
            break
    return terms


def top_examples(samples, labels, cluster_id, limit=3):
    selected = [sample for sample, label in zip(samples, labels) if int(label) == cluster_id]
    selected.sort(key=lambda sample: sample["char_len"], reverse=True)
    out = []
    for sample in selected[:limit]:
        preview = " ".join(sample["text"].split())[:220]
        out.append(
            {
                "id": sample["id"],
                "topic": sample["official_topic"],
                "format": sample["official_format"],
                "k24": sample["official_k24"],
                "url": sample["url"],
                "preview": preview,
            }
        )
    return out


def write_outputs(samples, x, inv_vocab, results, shards):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    golds = {
        "official_topic": [sample["official_topic"] for sample in samples],
        "official_format": [sample["official_format"] for sample in samples],
        "official_k24": [sample["official_k24"] for sample in samples],
    }
    metrics = []
    for k, result in results.items():
        row = {"k": k, "inertia": result["inertia"]}
        for name, labels in golds.items():
            row[f"{name}_purity"] = purity(result["labels"], labels)
            row[f"{name}_nmi"] = nmi(result["labels"], labels)
        metrics.append(row)

    main_k = 24 if 24 in results else sorted(results)[-1]
    main_labels = results[main_k]["labels"]

    jsonl_path = OUT_DIR / "clustered_samples.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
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
            "shard",
            "row_index",
            "official_topic",
            "official_format",
            "official_k24",
            "token_count",
            "char_len",
        ] + [f"cluster_k{k}" for k in sorted(results)] + ["url", "preview"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, sample in enumerate(samples):
            row = {
                "id": sample["id"],
                "shard": sample["shard"],
                "row_index": sample["row_index"],
                "official_topic": sample["official_topic"],
                "official_format": sample["official_format"],
                "official_k24": sample["official_k24"],
                "token_count": sample["token_count"],
                "char_len": sample["char_len"],
                "url": sample["url"],
                "preview": " ".join(sample["text"].split())[:220],
            }
            for k, result in results.items():
                row[f"cluster_k{k}"] = int(result["labels"][idx])
            writer.writerow(row)

    report_path = OUT_DIR / "cluster_report.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("# WebOrganizer Data Clustering Report\n\n")
        f.write(f"Generated with seed `{RANDOM_SEED}`.\n\n")
        f.write("## Downloaded Shards\n\n")
        for shard in shards:
            f.write(f"- `{shard['stem']}`\n")
        f.write(f"\nTotal sampled documents: `{len(samples)}`.\n")
        f.write(
            "Official annotations used only for evaluation: `domains_topics`, "
            "`domains_formats`, and `domains_clusters-k24`.\n\n"
        )

        f.write("## Metrics\n\n")
        f.write(
            "| k | inertia | topic purity | topic NMI | format purity | format NMI | k24 purity | k24 NMI |\n"
        )
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for item in metrics:
            f.write(
                f"| {item['k']} | {item['inertia']:.2f} | "
                f"{item['official_topic_purity']:.3f} | {item['official_topic_nmi']:.3f} | "
                f"{item['official_format_purity']:.3f} | {item['official_format_nmi']:.3f} | "
                f"{item['official_k24_purity']:.3f} | {item['official_k24_nmi']:.3f} |\n"
            )

        f.write(f"\n## Cluster Summary For k={main_k}\n\n")
        topic_table = contingency(main_labels, golds["official_topic"])
        format_table = contingency(main_labels, golds["official_format"])
        k24_table = contingency(main_labels, golds["official_k24"])
        for cluster_id in sorted(topic_table):
            indices = np.where(main_labels == cluster_id)[0]
            topic_counter = topic_table[cluster_id]
            format_counter = format_table[cluster_id]
            k24_counter = k24_table[cluster_id]
            length_values = [samples[i]["char_len"] for i in indices]
            token_values = [samples[i]["token_count"] for i in indices]
            f.write(f"### Cluster {cluster_id}\n\n")
            f.write(f"- size: {len(indices)}\n")
            f.write(f"- avg chars: {sum(length_values) / max(len(length_values), 1):.0f}\n")
            f.write(f"- avg WebOrganizer tokens: {sum(token_values) / max(len(token_values), 1):.0f}\n")
            f.write(f"- topic entropy: {entropy(topic_counter):.2f}\n")
            f.write(
                "- top official topics: "
                + ", ".join(f"`{label}` {count}" for label, count in topic_counter.most_common(5))
                + "\n"
            )
            f.write(
                "- top official formats: "
                + ", ".join(f"`{label}` {count}" for label, count in format_counter.most_common(5))
                + "\n"
            )
            f.write(
                "- top official k24: "
                + ", ".join(f"`{label}` {count}" for label, count in k24_counter.most_common(5))
                + "\n"
            )
            f.write(
                "- top terms: "
                + ", ".join(f"`{term}`" for term in top_terms_for_cluster(x, main_labels, inv_vocab, cluster_id))
                + "\n"
            )
            f.write("- examples:\n")
            for example in top_examples(samples, main_labels, cluster_id):
                preview = example["preview"].replace("`", "'")
                f.write(
                    f"  - `{example['id']}` topic={example['topic']} "
                    f"format={example['format']} k24={example['k24']}: {preview}\n"
                )
            f.write("\n")

        f.write("## Use In MoE Proposal\n\n")
        f.write(
            "- Treat each cluster as a document/segment-level latent class candidate `c`.\n"
        )
        f.write(
            "- Use the cluster posterior or soft assignment as `p(c|x)`, then inject it as a soft bias into token-level router logits.\n"
        )
        f.write(
            "- Do not restrict a document to a hard expert pool; this run is for latent context priors and diagnostics.\n"
        )

    meta_path = OUT_DIR / "run_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": DATASET,
                "seed": RANDOM_SEED,
                "num_samples": len(samples),
                "num_shards": len(shards),
                "shards": shards,
                "metrics": metrics,
                "main_k": main_k,
                "outputs": {
                    "report": str(report_path),
                    "assignments": str(csv_path),
                    "samples": str(jsonl_path),
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return report_path, csv_path, jsonl_path


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shards = select_shards()
    print("selected shards:", ", ".join(shard["stem"] for shard in shards))
    samples = collect_samples(shards)
    print(f"total samples: {len(samples)}")
    if len(samples) < 200:
        raise RuntimeError("too few samples collected")
    x, inv_vocab = build_tfidf(samples)
    print(f"tfidf shape: {x.shape}")
    results = {}
    for k in [8, 12, 16, 24, 32]:
        print(f"running kmeans k={k}")
        results[k] = run_kmeans(x, k)
    report_path, csv_path, jsonl_path = write_outputs(samples, x, inv_vocab, results, shards)
    print(f"report: {report_path}")
    print(f"assignments: {csv_path}")
    print(f"samples: {jsonl_path}")
    print(f"elapsed seconds: {time.time() - start:.1f}")


if __name__ == "__main__":
    main()
