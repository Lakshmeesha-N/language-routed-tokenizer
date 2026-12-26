"""
Offline Pre-Tokenization Script (CPU-only)
==========================================
Migrated from 100mil-token.ipynb. Supports:
  --mode balanced : 50/50 mix of local Kannada + HuggingFace FineWeb English
  --mode file     : single local .txt file (e.g., mixed Kannada+English)

Saves raw {"ids": [...], "tags": [...]} examples to a .pt file.
Baseline (BERT-only) IDs are derived cleanly in data_utils.py when needed,
or can be precomputed alongside routed IDs.

Usage:
    python -m scripts.pretokenize --mode file --input-txt data/raw/mixed.txt --out-file data/tokenized/mixed.pt
    python -m scripts.pretokenize --mode balanced --kn-lines 200000 --en-lines 400000
"""

import argparse
import os
import random
import torch
from datasets import load_dataset
from tqdm.auto import tqdm

from config.paths import PathConfig
from models.tokenizer import KannadaBertTokenizer


def load_kannada_lines(path: str, start_line: int, num_lines: int, max_len: int, tok: KannadaBertTokenizer):
    texts, seen, kept, skipped_empty, skipped_long = [], 0, 0, 0, 0
    with open(path, "r", encoding="utf-8") as f:
        pbar = tqdm(f, desc="Kannada", unit="line")
        for line in pbar:
            line = line.strip()
            if not line:
                continue
            if seen < start_line:
                seen += 1
                continue
            seen += 1

            ids, tags = tok.encode(line, return_tags=True)
            if not ids:
                skipped_empty += 1
                continue
            if len(ids) > max_len:
                skipped_long += 1
                continue

            texts.append((ids, tags))
            kept += 1
            if kept % 5000 == 0:
                pbar.set_postfix(kept=kept, empty=skipped_empty, long=skipped_long)
            if kept >= num_lines:
                break

    end_line = seen
    print(f"[DATA] Kannada: kept={kept}, empty={skipped_empty}, >{max_len}={skipped_long}, end_line={end_line}")
    return texts, end_line


def load_english_streaming(dataset_name: str, split: str, num_lines: int, max_len: int, tok: KannadaBertTokenizer):
    print(f"[STREAM] Loading {dataset_name} ({split})...")
    ds = load_dataset(dataset_name, split=split, streaming=True)
    texts, kept, skipped_empty, skipped_long = [], 0, 0, 0

    pbar = tqdm(ds, desc="English", unit="doc")
    for example in pbar:
        line = (example.get("text") or "").strip()
        if not line:
            continue
        ids, tags = tok.encode(line, return_tags=True)
        if not ids:
            skipped_empty += 1
            continue
        if len(ids) > max_len:
            skipped_long += 1
            continue

        texts.append((ids, tags))
        kept += 1
        if kept % 5000 == 0:
            pbar.set_postfix(kept=kept, empty=skipped_empty, long=skipped_long)
        if kept >= num_lines:
            break

    print(f"[DATA] English: kept={kept}, empty={skipped_empty}, >{max_len}={skipped_long}")
    return texts


def load_single_file(path: str, max_len: int, tok: KannadaBertTokenizer):
    texts, seen, kept, skipped_empty, skipped_long = [], 0, 0, 0, 0
    with open(path, "r", encoding="utf-8") as f:
        pbar = tqdm(f, desc="Input", unit="line")
        for line in pbar:
            line = line.strip()
            if not line:
                skipped_empty += 1
                continue
            seen += 1
            ids, tags = tok.encode(line, return_tags=True)
            if not ids:
                skipped_empty += 1
                continue
            if len(ids) > max_len:
                skipped_long += 1
                continue
            texts.append((ids, tags))
            kept += 1
            if kept % 5000 == 0:
                pbar.set_postfix(kept=kept, empty=skipped_empty, long=skipped_long)

    print(f"[DATA] File ({path}): scanned={seen}, kept={kept}, empty={skipped_empty}, >{max_len}={skipped_long}")
    return texts


def main():
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Pre-tokenize text into .pt shards for KannadaBERT")
    parser.add_argument("--mode", choices=["balanced", "file"], default="file")
    parser.add_argument("--input-txt", default="data/raw/mixed_fin.txt")
    parser.add_argument("--out-dir", default=paths.tokenized_dir)
    parser.add_argument("--out-file", default=None)
    parser.add_argument("--kn-corpus", default=paths.sangraha_path)
    parser.add_argument("--kn-start", type=int, default=0)
    parser.add_argument("--kn-lines", type=int, default=200_000)
    parser.add_argument("--en-lines", type=int, default=400_000)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k1-model", default=paths.k1_model_path)
    parser.add_argument("--bert-model", default=paths.bert_model_name)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = KannadaBertTokenizer(bert_model_name=args.bert_model, k1_model_path=args.k1_model)

    if args.mode == "balanced":
        kn, kn_end = load_kannada_lines(args.kn_corpus, args.kn_start, args.kn_lines, args.max_len, tok)
        en = load_english_streaming(paths.hf_english_dataset, paths.hf_english_split, args.en_lines, args.max_len, tok)
        n = min(len(kn), len(en))
        if n == 0:
            raise RuntimeError(
                f"Cannot build balanced dataset: kn={len(kn)}, en={len(en)}. "
                f"Check --kn-start (currently {args.kn_start}) and --kn-corpus ({args.kn_corpus})."
            )
        examples = (
            [{"ids": i, "tags": t, "source": "kannada"} for i, t in kn[:n]]
            + [{"ids": i, "tags": t, "source": "english"} for i, t in en[:n]]
        )
        random.Random(args.seed).shuffle(examples)
        out_path = args.out_file or os.path.join(
            args.out_dir, f"tokens_kn{args.kn_start}_{kn_end}_en_hf_{n}_50_50.pt"
        )
        payload = {
            "examples": examples,
            "kannada_start_line": args.kn_start,
            "kannada_end_line": kn_end,
            "english_source": paths.hf_english_dataset,
            "num_kannada": n,
            "num_english": n,
            "max_len": args.max_len,
        }
    else:
        items = load_single_file(args.input_txt, args.max_len, tok)
        examples = [{"ids": i, "tags": t} for i, t in items]
        out_path = args.out_file or os.path.join(args.out_dir, "tokenized_output.pt")
        payload = {"examples": examples, "input_path": args.input_txt, "max_len": args.max_len}

    torch.save(payload, out_path)
    print(f"[SAVED] {len(examples):,} examples -> {out_path}")


if __name__ == "__main__":
    main()
