import argparse
import hashlib
import json
import os
import random
import sqlite3
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import HfApi, hf_hub_download


DATASET = "Skylion007/openwebtext"
PILOT_REVISION = "433fe0f44ed7894fea29c08b3202aa348ccc6369"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(output, revision=PILOT_REVISION, seed=42, val_tokens=2_000_000):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if not manifest.get("all_training_shards") or manifest["revision"] != revision or manifest["seed"] != seed:
            raise ValueError("Existing dataset does not match the requested full-corpus preparation")
        if manifest["counts"]["val"] != val_tokens:
            raise ValueError("Existing validation token count differs")
        for split in ("train", "val"):
            if (output / f"{split}.bin").stat().st_size != manifest["counts"][split] * 2:
                raise ValueError(f"Incorrect {split} file size")
            if file_hash(output / f"{split}.bin") != manifest["sha256"][split]:
                raise ValueError(f"Incorrect {split} file checksum")
        print("Using verified full OpenWebText corpus", flush=True)
        return
    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=revision)
    files = sorted(f for f in files if f.startswith("plain_text/train/") and f.endswith(".parquet"))
    if not files:
        raise ValueError("No training shards found")
    random.Random(seed).shuffle(files)
    settings = dict(dataset=DATASET, revision=revision, seed=seed, val_tokens=val_tokens, files=files)
    db = sqlite3.connect(output / "preparation.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
    row = db.execute("SELECT value FROM metadata WHERE key='state'").fetchone()
    if row:
        state = json.loads(row[0])
        if state["settings"] != settings:
            raise ValueError("Cannot resume preparation with different settings")
    else:
        state = dict(settings=settings, completed=[], counts={"train": 0, "val": 0},
                     documents={"train": 0, "val": 0}, duplicates=0)
        db.execute("INSERT INTO metadata VALUES ('state', ?)", (json.dumps(state),))
        db.commit()
    handles = {}
    for split in ("train", "val"):
        path = output / f"{split}.bin.partial"
        final = output / f"{split}.bin"
        if not path.exists() and final.exists():
            final.replace(path)
        handle = path.open("r+b" if path.exists() else "w+b")
        expected = state["counts"][split] * 2
        if path.stat().st_size < expected:
            raise ValueError(f"Truncated {split} data before last committed shard")
        handle.truncate(expected)
        handle.seek(expected)
        handles[split] = handle
    encoding = tiktoken.get_encoding("gpt2")
    started = time.time()
    try:
        for filename in files[len(state["completed"]):]:
            print(f"Downloading {filename} ({len(state['completed']) + 1}/{len(files)})", flush=True)
            local = hf_hub_download(DATASET, filename, repo_type="dataset", revision=revision)
            db.execute("BEGIN")
            for batch in pq.ParquetFile(local).iter_batches(batch_size=512, columns=["text"]):
                texts = batch.column(0).to_pylist()
                token_lists = encoding.encode_ordinary_batch(texts, num_threads=8)
                for text, ids in zip(texts, token_lists):
                    digest = hashlib.sha256(text.encode("utf-8")).digest()
                    inserted = db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount
                    if not inserted:
                        state["duplicates"] += 1
                        continue
                    split = "val" if int.from_bytes(digest[:8], "big") % 50 == 0 else "train"
                    if split == "val" and state["counts"][split] >= val_tokens:
                        continue
                    ids.append(encoding.eot_token)
                    if split == "val":
                        ids = ids[:val_tokens - state["counts"][split]]
                    handles[split].write(np.asarray(ids, dtype="<u2").tobytes())
                    state["counts"][split] += len(ids)
                    state["documents"][split] += 1
            for handle in handles.values():
                handle.flush()
                os.fsync(handle.fileno())
            state["completed"].append(filename)
            db.execute("UPDATE metadata SET value=? WHERE key='state'", (json.dumps(state),))
            db.commit()
            progress = dict(shards=len(state["completed"]), total_shards=len(files), counts=state["counts"],
                            documents=state["documents"], duplicates=state["duplicates"], seconds=time.time() - started)
            temporary = output / "progress.json.partial"
            temporary.write_text(json.dumps(progress, indent=2) + "\n")
            temporary.replace(output / "progress.json")
            print(json.dumps(progress), flush=True)
    finally:
        db.rollback()
        db.close()
        for handle in handles.values():
            handle.close()
    if state["counts"]["val"] < val_tokens:
        raise ValueError("Insufficient validation tokens")
    hashes = {split: file_hash(output / f"{split}.bin.partial") for split in ("train", "val")}
    for split in ("train", "val"):
        (output / f"{split}.bin.partial").replace(output / f"{split}.bin")
    manifest = dict(dataset=DATASET, revision=revision, files=files, all_training_shards=True,
                    seed=seed, tokenizer="gpt2", eot=encoding.eot_token, dtype="uint16-little-endian",
                    split_rule="sha256(document) first 8 bytes modulo 50 == 0 is validation",
                    deduplicate="exact document SHA256 across all processed shards", counts=state["counts"],
                    documents=state["documents"], duplicates=state["duplicates"], sha256=hashes)
    temporary = manifest_path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/owt_full"))
    parser.add_argument("--revision", default=PILOT_REVISION)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    args = parser.parse_args()
    prepare(args.output, args.revision, args.seed, args.val_tokens)
