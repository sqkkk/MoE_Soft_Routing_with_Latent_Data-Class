import argparse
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

OUT_DIR = ROOT / "data_clustering" / "weborganizer_router"
RAW_DIR = OUT_DIR / "raw"
SPLIT_DIR = OUT_DIR / "splits"
MODEL_DIR = OUT_DIR / "router_model"
RANDOM_SEED = 20260603

HASH_DIM = 16384
MIN_CHARS = 500
MAX_CHARS = 30000
MIN_TOKENS = 80
MAX_TOKENS = 4096
MIN_ENGLISH_CONFIDENCE = 0.80
TRAIN_PER_K24 = 5000
VAL_PER_K24 = 700
TEST_PER_K24 = 700
POSTERIOR_TOP_K = 8


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{1,}|[0-9]+")
ADULT_RE = re.compile(
    r"\b(porn|xxx|pussy|anal|fuck|nude|naked|escort|camgirl|blowjob|sex)\b",
    re.IGNORECASE,
)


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


def list_shards(target_doc_gib, all_shards=False):
    docs_items = tree("documents")
    docs = {stem_for_path(item["path"]): item for item in docs_items}
    required_folders = {
        "clusters_k24": "domains_clusters-k24",
        "clusters_k576": "domains_clusters-k576",
        "tokens": "tokens",
    }
    paths_by_key = {
        key: {stem_for_path(item["path"]): item["path"] for item in tree(folder)}
        for key, folder in required_folders.items()
    }
    common = set(docs)
    for paths in paths_by_key.values():
        common &= set(paths)
    optional_folders = {
        "topics": "domains_topics",
        "formats": "domains_formats",
    }
    optional_paths_by_key = {
        key: {stem_for_path(item["path"]): item["path"] for item in tree(folder)}
        for key, folder in optional_folders.items()
    }
    selected = []
    total_size = 0
    for stem in sorted(common):
        doc_item = docs[stem]
        doc_size = int(doc_item.get("size") or 0)
        selected.append(
            {
                "stem": stem,
                "doc_size": doc_size,
                "documents": doc_item["path"],
                **{key: paths[stem] for key, paths in paths_by_key.items()},
                **{
                    key: paths.get(stem)
                    for key, paths in optional_paths_by_key.items()
                },
            }
        )
        total_size += doc_size
        if not all_shards and total_size >= target_doc_gib * 1024**3:
            break
    if not all_shards and total_size < target_doc_gib * 1024**3:
        raise RuntimeError(
            f"only found {total_size / 1024**3:.2f} GiB of compatible shards"
        )
    return selected


def download_file(remote_path, max_retries=6):
    local_path = RAW_DIR / remote_path
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{remote_path}?download=true"
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    for attempt in range(1, max_retries + 1):
        try:
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"downloading {remote_path}", flush=True)
            with urllib.request.urlopen(url, timeout=300) as response, tmp_path.open("wb") as f:
                total = int(response.headers.get("Content-Length") or 0)
                downloaded = 0
                last_print = time.time()
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if total and now - last_print > 1.0:
                        print(f"  {downloaded / total:5.1%}", end="\r", flush=True)
                        last_print = now
            tmp_path.replace(local_path)
            print(
                f"  saved {local_path.name} ({local_path.stat().st_size / 1024 / 1024:.1f} MB)",
                flush=True,
            )
            return local_path
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt >= max_retries:
                raise
            wait = min(45, 3 * attempt)
            print(
                f"  download failed ({type(exc).__name__}); retry {attempt}/{max_retries} in {wait}s",
                flush=True,
            )
            time.sleep(wait)


def load_array(path):
    return np.load(path, allow_pickle=False)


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
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue
            if buffer.strip():
                try:
                    yield json.loads(buffer)
                except json.JSONDecodeError:
                    return


def split_caps_full(split_counts, split_caps):
    for split, cap in split_caps.items():
        for k24 in range(24):
            if split_counts[split][k24] < cap:
                return False
    return True


def stable_hash(text):
    return int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16)


def split_for_id(sample_id):
    bucket = stable_hash(sample_id) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def english_confidence(row):
    language = row.get("language_id_whole_page_fasttext")
    if isinstance(language, dict):
        return float(language.get("en") or 0.0)
    return 0.0


def text_quality_flags(text):
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text[:20000])]
    flags = []
    if ADULT_RE.search(text[:5000]):
        flags.append("adult_keyword")
    if tokens:
        unique_ratio = len(set(tokens)) / len(tokens)
        digit_ratio = sum(token.isdigit() for token in tokens) / len(tokens)
        if unique_ratio < 0.08:
            flags.append("low_unique_token_ratio")
        if digit_ratio > 0.35:
            flags.append("high_digit_ratio")
    else:
        flags.append("no_alpha_tokens")
    return flags


def passes_filter(row, token_count):
    text = str(row.get("text") or "").strip()
    if len(text) < MIN_CHARS or len(text) > MAX_CHARS:
        return False
    if token_count < MIN_TOKENS or token_count > MAX_TOKENS:
        return False
    if english_confidence(row) < MIN_ENGLISH_CONFIDENCE:
        return False
    return True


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


def hashed_vector(text):
    counts = Counter()
    for term in tokenize(text):
        idx = stable_hash(term) % HASH_DIM
        counts[idx] += 1
    if not counts:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float32)
    indices = np.fromiter(counts.keys(), dtype=np.int32)
    values = np.fromiter((math.log1p(v) for v in counts.values()), dtype=np.float32)
    norm = float(np.sqrt(np.sum(values * values)))
    if norm > 0:
        values /= norm
    return indices, values


class CentroidBuilder:
    def __init__(self):
        self.k24_sums = np.zeros((24, HASH_DIM), dtype=np.float32)
        self.k24_counts = np.zeros(24, dtype=np.int64)
        self.k576_sums = np.zeros((576, HASH_DIM), dtype=np.float32)
        self.k576_counts = np.zeros(576, dtype=np.int64)
        self.k24_terms = [Counter() for _ in range(24)]

    def update(self, text, k24, k576):
        indices, values = hashed_vector(text)
        if len(indices) == 0:
            return
        self.k24_sums[k24, indices] += values
        self.k24_counts[k24] += 1
        self.k576_sums[k576, indices] += values
        self.k576_counts[k576] += 1
        self.k24_terms[k24].update(tokenize(text, max_tokens=350))

    @staticmethod
    def normalize(sums):
        norms = np.linalg.norm(sums, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return sums / norms

    def save(self):
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            MODEL_DIR / "weborganizer_centroid_router.npz",
            k24_centroids=self.normalize(self.k24_sums),
            k24_counts=self.k24_counts,
            k576_centroids=self.normalize(self.k576_sums),
            k576_counts=self.k576_counts,
            hash_dim=np.array([HASH_DIM], dtype=np.int64),
            seed=np.array([RANDOM_SEED], dtype=np.int64),
        )
        with (MODEL_DIR / "k24_top_terms.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    str(i): self.k24_terms[i].most_common(60)
                    for i in range(len(self.k24_terms))
                },
                f,
                ensure_ascii=False,
                indent=2,
            )


def write_router_module():
    path = MODEL_DIR / "weborganizer_latent_router.py"
    tmp_path = path.with_suffix(".py.tmp")
    tmp_path.write_text(
        '''import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{1,}|[0-9]+")
STOPWORDS = {
    "a", "about", "also", "an", "and", "are", "as", "at", "be", "by", "can",
    "for", "from", "has", "have", "he", "in", "is", "it", "its", "not", "of",
    "on", "or", "that", "the", "their", "this", "to", "was", "were", "will",
    "with", "you", "your",
}


def stable_hash(text):
    return int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16)


def tokenize(text, max_tokens=1400):
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    clean = []
    for token in tokens:
        if token in STOPWORDS or len(token) > 36:
            continue
        clean.append(token)
        if len(clean) >= max_tokens:
            break
    terms = list(clean)
    for i in range(len(clean) - 1):
        terms.append(clean[i] + "__" + clean[i + 1])
    return terms


def hashed_vector(text, dim):
    counts = Counter()
    for term in tokenize(text):
        counts[stable_hash(term) % dim] += 1
    if not counts:
        return np.zeros(dim, dtype=np.float32)
    x = np.zeros(dim, dtype=np.float32)
    for idx, count in counts.items():
        x[idx] = math.log1p(count)
    norm = float(np.linalg.norm(x))
    return x / norm if norm > 0 else x


class WebOrganizerLatentRouter:
    def __init__(self, model_path=None, temperature_k24=10.0, temperature_k576=8.0):
        if model_path is None:
            model_path = Path(__file__).with_name("weborganizer_centroid_router.npz")
        data = np.load(model_path)
        self.k24_centroids = data["k24_centroids"]
        self.k576_centroids = data["k576_centroids"]
        self.hash_dim = int(data["hash_dim"][0])
        self.temperature_k24 = temperature_k24
        self.temperature_k576 = temperature_k576

    @staticmethod
    def _softmax(scores, temperature):
        logits = scores * temperature
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        return probs / np.sum(probs)

    @staticmethod
    def _top(probs, top_k):
        order = np.argsort(probs)[::-1][:top_k]
        return [(int(i), float(probs[i])) for i in order]

    def route(self, text, top_k=8):
        x = hashed_vector(text, self.hash_dim)
        k24_probs = self._softmax(self.k24_centroids @ x, self.temperature_k24)
        k576_probs = self._softmax(self.k576_centroids @ x, self.temperature_k576)
        return {
            "p_k24_top": self._top(k24_probs, top_k),
            "p_k576_top": self._top(k576_probs, top_k),
            "pred_k24": int(np.argmax(k24_probs)),
            "pred_k576": int(np.argmax(k576_probs)),
        }
''',
        encoding="utf-8",
    )
    tmp_path.replace(path)


def posterior_from_centroids(text, centroids, temperature, top_k=POSTERIOR_TOP_K):
    indices, values = hashed_vector(text)
    if len(indices) == 0:
        probs = np.ones(centroids.shape[0], dtype=np.float32) / centroids.shape[0]
    else:
        scores = centroids[:, indices] @ values
        logits = scores * temperature
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / np.sum(probs)
    order = np.argsort(probs)[::-1][:top_k]
    return [(int(i), float(probs[i])) for i in order], int(order[0])


def add_posteriors(input_path, output_path, k24_centroids):
    count = 0
    with input_path.open("r", encoding="utf-8") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for line in src:
            record = json.loads(line)
            p24, pred24 = posterior_from_centroids(record["text"], k24_centroids, 10.0)
            record["p_k24_top"] = p24
            record["centroid_pred_k24"] = pred24
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def evaluate_split(path):
    metrics = {
        "count": 0,
        "k24_top1": 0,
        "k24_top3": 0,
        "k24_top8": 0,
        "avg_k24_conf": 0.0,
    }
    by_k24 = Counter()
    pred_by_k24 = Counter()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            metrics["count"] += 1
            k24 = int(record["official_k24"])
            top24 = [int(item[0]) for item in record["p_k24_top"]]
            if k24 == top24[0]:
                metrics["k24_top1"] += 1
            if k24 in top24[:3]:
                metrics["k24_top3"] += 1
            if k24 in top24[:8]:
                metrics["k24_top8"] += 1
            metrics["avg_k24_conf"] += float(record["p_k24_top"][0][1])
            by_k24[k24] += 1
            pred_by_k24[top24[0]] += 1
    n = max(metrics["count"], 1)
    for key in list(metrics):
        if key != "count":
            metrics[key] = metrics[key] / n
    metrics["official_k24_coverage"] = len(by_k24)
    metrics["pred_k24_coverage"] = len(pred_by_k24)
    return metrics


def record_for_doc(row, shard, idx, topics, formats, clusters_k24, clusters_k576, tokens):
    text = str(row.get("text") or "").strip()
    flags = text_quality_flags(text)
    return {
        "id": f"{shard['stem']}:{idx}",
        "dataset": DATASET,
        "shard": shard["stem"],
        "row_index": idx,
        "url": row.get("url"),
        "text": text,
        "char_len": len(text),
        "token_count": int(tokens[idx]),
        "official_topic": int(topics[idx]),
        "official_format": int(formats[idx]),
        "official_k24": int(clusters_k24[idx]),
        "official_k576": int(clusters_k576[idx]),
        "english_confidence": english_confidence(row),
        "quality_flags": flags,
    }


def process(args):
    random.seed(RANDOM_SEED)
    for path in [OUT_DIR, RAW_DIR, SPLIT_DIR, MODEL_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    shards = list_shards(args.target_doc_gib, all_shards=args.all_shards)
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(shards)
    total_doc_size = sum(shard["doc_size"] for shard in shards)
    print(
        f"selected {len(shards)} shards, compressed documents {total_doc_size / 1024**3:.2f} GiB"
        ,
        flush=True,
    )

    raw_split_paths = {
        "train": SPLIT_DIR / "router_train.raw.jsonl",
        "val": SPLIT_DIR / "router_val.raw.jsonl",
        "test": SPLIT_DIR / "router_test.raw.jsonl",
    }
    final_split_paths = {
        "train": SPLIT_DIR / "router_train.jsonl",
        "val": SPLIT_DIR / "router_val.jsonl",
        "test": SPLIT_DIR / "router_test.jsonl",
    }
    split_caps = {
        "train": TRAIN_PER_K24,
        "val": VAL_PER_K24,
        "test": TEST_PER_K24,
    }
    split_counts = {split: Counter() for split in split_caps}
    split_total = Counter()
    indexed = 0
    scanned = 0
    filtered = 0
    written = 0
    label_counts = Counter()
    topic_counts = Counter()
    format_counts = Counter()
    quality_flags = Counter()
    shard_stats = []
    builder = CentroidBuilder()

    split_files = {
        split: path.open("w", encoding="utf-8") for split, path in raw_split_paths.items()
    }
    try:
        for shard_no, shard in enumerate(shards, 1):
            print(f"[{shard_no}/{len(shards)}] preparing {shard['stem']}", flush=True)
            local_paths = {
                key: download_file(remote)
                for key, remote in shard.items()
                if key not in {"stem", "doc_size"} and remote is not None
            }
            clusters_k24 = load_array(local_paths["clusters_k24"])
            clusters_k576 = load_array(local_paths["clusters_k576"])
            tokens = load_array(local_paths["tokens"])
            indexed += len(tokens)
            topics = (
                load_array(local_paths["topics"])
                if "topics" in local_paths
                else np.full(len(tokens), -1, dtype=np.int32)
            )
            formats = (
                load_array(local_paths["formats"])
                if "formats" in local_paths
                else np.full(len(tokens), -1, dtype=np.int32)
            )
            shard_scanned = 0
            shard_filtered = 0
            shard_written = 0

            if split_caps_full(split_counts, split_caps):
                shard_stats.append(
                    {
                        "stem": shard["stem"],
                        "compressed_bytes": shard["doc_size"],
                        "indexed_docs": int(len(tokens)),
                        "scanned_docs": 0,
                        "filtered_docs": 0,
                        "written_docs": 0,
                        "skipped_body_after_split_full": True,
                    }
                )
                print(
                    f"  indexed={len(tokens)} body-scan=skipped splits={dict(split_total)}",
                    flush=True,
                )
                continue

            for idx, row in enumerate(iter_zst_jsonl(local_paths["documents"])):
                if idx >= len(tokens):
                    break
                scanned += 1
                shard_scanned += 1
                token_count = int(tokens[idx])
                if not passes_filter(row, token_count):
                    continue
                filtered += 1
                shard_filtered += 1
                k24 = int(clusters_k24[idx])
                split = split_for_id(f"{shard['stem']}:{idx}")
                if split_counts[split][k24] >= split_caps[split]:
                    continue
                record = record_for_doc(
                    row,
                    shard,
                    idx,
                    topics,
                    formats,
                    clusters_k24,
                    clusters_k576,
                    tokens,
                )
                split_counts[split][k24] += 1
                split_total[split] += 1
                label_counts[record["official_k24"]] += 1
                topic_counts[record["official_topic"]] += 1
                format_counts[record["official_format"]] += 1
                quality_flags.update(record["quality_flags"])
                split_files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                shard_written += 1
                if split == "train":
                    builder.update(
                        record["text"],
                        record["official_k24"],
                        record["official_k576"],
                    )

            shard_stats.append(
                {
                    "stem": shard["stem"],
                    "compressed_bytes": shard["doc_size"],
                    "indexed_docs": int(len(tokens)),
                    "scanned_docs": shard_scanned,
                    "filtered_docs": shard_filtered,
                    "written_docs": shard_written,
                    "skipped_body_after_split_full": False,
                }
            )
            print(
                f"  scanned={shard_scanned} filtered={shard_filtered} written={shard_written} "
                f"splits={dict(split_total)}",
                flush=True,
            )
    finally:
        for f in split_files.values():
            f.close()

    builder.save()
    write_router_module()
    centroids = np.load(MODEL_DIR / "weborganizer_centroid_router.npz")
    k24_centroids = centroids["k24_centroids"]
    posterior_counts = {}
    for split in ["train", "val", "test"]:
        posterior_counts[split] = add_posteriors(
            raw_split_paths[split], final_split_paths[split], k24_centroids
        )

    evals = {split: evaluate_split(final_split_paths[split]) for split in ["train", "val", "test"]}
    metadata = {
        "dataset": DATASET,
        "seed": RANDOM_SEED,
        "target_doc_gib": args.target_doc_gib,
        "all_shards": args.all_shards,
        "selected_shards": len(shards),
        "compressed_document_gib": total_doc_size / 1024**3,
        "indexed_docs": indexed,
        "scanned_docs": scanned,
        "filtered_docs": filtered,
        "written_docs": written,
        "split_counts": dict(split_total),
        "k24_counts": {str(k): int(v) for k, v in sorted(label_counts.items())},
        "topic_counts": {str(k): int(v) for k, v in sorted(topic_counts.items())},
        "format_counts": {str(k): int(v) for k, v in sorted(format_counts.items())},
        "quality_flags": dict(quality_flags),
        "shards": shards,
        "shard_stats": shard_stats,
        "posterior_counts": posterior_counts,
        "evaluation": evals,
        "outputs": {
            "train": str(final_split_paths["train"]),
            "val": str(final_split_paths["val"]),
            "test": str(final_split_paths["test"]),
            "centroids": str(MODEL_DIR / "weborganizer_centroid_router.npz"),
            "router": str(MODEL_DIR / "weborganizer_latent_router.py"),
            "top_terms": str(MODEL_DIR / "k24_top_terms.json"),
        },
    }
    with (OUT_DIR / "router_dataset_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    write_report(metadata)
    return metadata


def write_report(metadata):
    top_terms = json.loads((MODEL_DIR / "k24_top_terms.json").read_text(encoding="utf-8"))
    report_path = OUT_DIR / "router_data_report.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("# WebOrganizer Latent Router Data Report\n\n")
        f.write("## Scale\n\n")
        f.write(f"- Selected shards: `{metadata['selected_shards']}`\n")
        f.write(f"- Compressed document cache: `{metadata['compressed_document_gib']:.2f} GiB`\n")
        f.write(f"- Indexed documents from selected shards: `{metadata['indexed_docs']}`\n")
        f.write(f"- Body-scanned documents for this balanced split: `{metadata['scanned_docs']}`\n")
        f.write(f"- Filter-passing documents: `{metadata['filtered_docs']}`\n")
        f.write(f"- Written router examples: `{metadata['written_docs']}`\n")
        f.write(f"- Splits: `{metadata['split_counts']}`\n\n")

        f.write("## Router Targets\n\n")
        f.write("- Primary latent class: WebOrganizer official `domains_clusters-k24`.\n")
        f.write("- Fine latent class candidate: WebOrganizer official `domains_clusters-k576`.\n")
        f.write("- Auxiliary diagnostics: `domains_topics`, `domains_formats`, token counts, language confidence, quality flags.\n")
        f.write("- The output posterior is centroid based and should be treated as a soft prior `p(c|x)`, not as a hard expert pool.\n\n")

        f.write("## Centroid Router Evaluation\n\n")
        f.write("| split | n | k24 top1 | k24 top3 | k24 top8 | avg k24 conf | official k24 coverage | predicted k24 coverage |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for split, metrics in metadata["evaluation"].items():
            f.write(
                f"| {split} | {metrics['count']} | {metrics['k24_top1']:.3f} | "
                f"{metrics['k24_top3']:.3f} | {metrics['k24_top8']:.3f} | "
                f"{metrics['avg_k24_conf']:.3f} | "
                f"{metrics['official_k24_coverage']} | {metrics['pred_k24_coverage']} |\n"
            )

        f.write("\n## k24 Class Coverage\n\n")
        f.write("| k24 | examples | top terms |\n")
        f.write("|---:|---:|---|\n")
        for label, count in sorted(metadata["k24_counts"].items(), key=lambda item: int(item[0])):
            terms = ", ".join(f"`{term}`" for term, _ in top_terms.get(label, [])[:16])
            f.write(f"| {label} | {count} | {terms} |\n")

        f.write("\n## Outputs\n\n")
        for name, path in metadata["outputs"].items():
            f.write(f"- `{name}`: `{path}`\n")

        f.write("\n## Readiness Notes\n\n")
        f.write("- This package is directly usable to train a neural class router: use `text -> official_k24` and optionally distill `p_k24_top`.\n")
        f.write("- The provided centroid router can be used immediately as a non-neural `p(c|x)` initializer/baseline.\n")
        f.write("- In the MoE model, inject `p(c|x)` as an additive router-logit prior; do not constrain tokens to a hard expert pool.\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-doc-gib", type=float, default=10.0)
    parser.add_argument(
        "--all-shards",
        action="store_true",
        help="Process every WebOrganizer document shard that has k24/k576/token annotations.",
    )
    return parser.parse_args()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    start = time.time()
    metadata = process(args)
    print(json.dumps(metadata["evaluation"], ensure_ascii=False, indent=2))
    print(f"report: {OUT_DIR / 'router_data_report.md'}")
    print(f"elapsed seconds: {time.time() - start:.1f}")


if __name__ == "__main__":
    main()
