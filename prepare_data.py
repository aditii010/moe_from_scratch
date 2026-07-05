"""
STEP -1 (run this first) — Data pipeline.

Character-level tokenizer over the tinyshakespeare corpus, in the same
spirit as nanoGPT's prepare.py: simple, auditable, no tokenizer library
dependency, so the entire data path is something you can read top to
bottom in two minutes.

Swap in your own corpus any time with --local_file path/to/your.txt — the
rest of the pipeline (train.py, benchmark.py, visualize_routing.py) doesn't
care where the text came from, only that meta.pkl/train.bin/val.bin exist.

Usage:
    python data/prepare_data.py                       # downloads tinyshakespeare
    python data/prepare_data.py --local_file mine.txt  # use your own corpus
"""
import os
import pickle
import argparse
import urllib.request

import numpy as np

DEFAULT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main(out_dir: str, url: str, local_file: str | None):
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "input.txt")

    if local_file:
        with open(local_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        if not os.path.exists(raw_path):
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, raw_path)
        with open(raw_path, "r", encoding="utf-8") as f:
            text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = len(ids)
    train_ids, val_ids = ids[: int(n * 0.9)], ids[int(n * 0.9):]

    train_ids.tofile(os.path.join(out_dir, "train.bin"))
    val_ids.tofile(os.path.join(out_dir, "val.bin"))
    with open(os.path.join(out_dir, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "stoi": stoi, "itos": itos}, f)

    print(f"vocab_size={vocab_size}  train_tokens={len(train_ids):,}  val_tokens={len(val_ids):,}")
    print(f"wrote train.bin / val.bin / meta.pkl to {out_dir}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--local_file", default=None, help="path to your own .txt corpus")
    args = p.parse_args()
    main(args.out_dir, args.url, args.local_file)
