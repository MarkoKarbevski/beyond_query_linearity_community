import argparse
import hashlib
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import HfApi, hf_hub_download


def prepare(output, train_tokens, val_tokens, seed):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for split, target in (("train", train_tokens), ("val", val_tokens)):
            assert manifest["counts"][split] >= target
            assert (output / f"{split}.bin").stat().st_size == 2 * manifest["counts"][split]
        print("Using completed dataset", manifest_path, flush=True)
        return
    dataset = "Skylion007/openwebtext"
    revision = HfApi().dataset_info(dataset, revision="refs/convert/parquet").sha
    files = HfApi().list_repo_files(dataset, repo_type="dataset", revision=revision)
    files = sorted(f for f in files if f.startswith("plain_text/train/") and f.endswith(".parquet"))
    assert files
    random.Random(seed).shuffle(files)
    encoding = tiktoken.get_encoding("gpt2")
    targets = {"train": train_tokens, "val": val_tokens}
    counts = {"train": 0, "val": 0}
    documents = {"train": 0, "val": 0}
    digests = {split: hashlib.sha256() for split in counts}
    handles = {split: (output / f"{split}.bin.partial").open("wb") for split in counts}
    seen = set()
    used = []
    started = time.time()
    try:
        for filename in files:
            print("Downloading", filename, flush=True)
            local = hf_hub_download(dataset, filename, repo_type="dataset", revision=revision)
            used.append(filename)
            for batch in pq.ParquetFile(local).iter_batches(batch_size=512, columns=["text"]):
                texts = batch.column(0).to_pylist()
                encoded = encoding.encode_ordinary_batch(texts, num_threads=8)
                for text, ids in zip(texts, encoded):
                    digest = hashlib.sha256(text.encode("utf-8")).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    split = "val" if int.from_bytes(digest[:8], "big") % 50 == 0 else "train"
                    if counts[split] >= targets[split]:
                        continue
                    ids.append(encoding.eot_token)
                    payload = np.asarray(ids[:targets[split] - counts[split]], dtype="<u2").tobytes()
                    handles[split].write(payload)
                    digests[split].update(payload)
                    counts[split] += len(payload) // 2
                    documents[split] += 1
                if all(counts[s] >= targets[s] for s in counts):
                    break
            print(json.dumps({"counts": counts, "seconds": time.time() - started}), flush=True)
            if all(counts[s] >= targets[s] for s in counts):
                break
        if not all(counts[s] >= targets[s] for s in counts):
            raise RuntimeError(f"Insufficient data: {counts}")
    finally:
        for handle in handles.values():
            handle.close()
    for split in counts:
        (output / f"{split}.bin.partial").replace(output / f"{split}.bin")
    manifest = dict(dataset=dataset, revision=revision, files=used, seed=seed,
                    tokenizer="gpt2", eot=encoding.eot_token, dtype="uint16-little-endian",
                    split_rule="sha256(document) first 8 bytes modulo 50 == 0 is validation",
                    deduplicate="exact document SHA256 within processed shards",
                    counts=counts, documents=documents,
                    sha256={s: digests[s].hexdigest() for s in counts})
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/owt_pilot"))
    parser.add_argument("--train-tokens", type=int, default=110_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.output, args.train_tokens, args.val_tokens, args.seed)
