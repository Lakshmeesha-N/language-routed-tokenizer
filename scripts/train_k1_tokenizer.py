"""
Train K1 (Kannada) SentencePiece Unigram Tokenizer
==================================================
Migrated from notebook4df7cb79ef.ipynb:
  1. Merge & deduplicate Sangraha + Wikipedia Kannada corpora
  2. Reservoir-sample down to sample_size lines
  3. Train SentencePiece Unigram (vocab_size=24000)
  4. Evaluate held-out fertility (tokens/word) and compression (chars/token)

Usage:
    python -m scripts.train_k1_tokenizer --sangraha ... --wiki ... --out-dir data/tokenizer
"""

import argparse
import os
import random
import threading
import time

import sentencepiece as spm
from tqdm import tqdm

from config.paths import PathConfig


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _count_lines(path: str) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def merge_and_dedupe(sources: list[str], merged_path: str) -> int:
    total_lines = sum(_count_lines(p) for p in sources)
    _log(f"Total input lines: {total_lines:,}")
    seen: set[str] = set()
    kept = dropped = 0

    with open(merged_path, "w", encoding="utf-8") as fout:
        with tqdm(total=total_lines, desc="Merging+deduping", unit="lines") as pbar:
            for path in sources:
                if not path or not os.path.exists(path):
                    continue
                with open(path, encoding="utf-8") as fin:
                    for line in fin:
                        line = line.strip()
                        if not line or line in seen:
                            dropped += 1
                        else:
                            seen.add(line)
                            fout.write(line + "\n")
                            kept += 1
                        pbar.update(1)

    _log(f"Merge complete. Kept: {kept:,} | Dropped: {dropped:,}")
    return kept


def reservoir_sample(merged_path: str, sample_path: str, sample_size: int, seed: int = 42) -> None:
    random.seed(seed)
    reservoir: list[str] = []
    with open(merged_path, encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Reservoir sampling")):
            if i < sample_size:
                reservoir.append(line)
            else:
                j = random.randint(0, i)
                if j < sample_size:
                    reservoir[j] = line

    os.remove(merged_path)
    with open(sample_path, "w", encoding="utf-8") as f:
        f.writelines(reservoir)
    _log(f"Sample saved ({len(reservoir):,} lines) -> {sample_path}")


def train_sentencepiece(
    sample_path: str,
    model_prefix: str,
    vocab_size: int = 24000,
    max_sentence_length: int = 4192,
) -> None:
    stop_hb = threading.Event()

    def heartbeat():
        start = time.time()
        while not stop_hb.wait(60):
            _log(f"...still training SentencePiece ({(time.time() - start) / 60:.1f} min)")

    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    try:
        spm.SentencePieceTrainer.train(
            input=sample_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="unigram",
            character_coverage=0.9999,
            max_sentence_length=max_sentence_length,
            num_threads=os.cpu_count() or 4,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
            normalization_rule_name="nfkc",
            train_extremely_large_corpus=False,
        )
    finally:
        stop_hb.set()
        hb.join()
    _log(f"Tokenizer saved -> {model_prefix}.model / {model_prefix}.vocab")


def evaluate_heldout_fertility(
    model_path: str,
    sample_path: str,
    sources: list[str],
    held_out_size: int = 5000,
    seed: int = 123,
) -> None:
    sp = spm.SentencePieceProcessor(model_file=model_path)
    with open(sample_path, encoding="utf-8") as f:
        trained_lines = {line.strip() for line in f}

    random.seed(seed)
    candidates: list[str] = []
    for path in sources:
        if not path or not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and line not in trained_lines:
                    candidates.append(line)
                    if len(candidates) >= held_out_size * 5:
                        break
        if len(candidates) >= held_out_size * 5:
            break

    held_out = random.sample(candidates, min(held_out_size, len(candidates)))
    tokens = words = chars = 0
    for line in held_out:
        tokens += len(sp.encode(line, out_type=str))
        words += len(line.split())
        chars += len(line)

    _log(f"Held-out Fertility ({len(held_out):,} unseen lines): {tokens / max(words, 1):.3f} tokens/word")
    _log(f"Held-out Compression: {chars / max(tokens, 1):.3f} chars/token")


def main():
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Train custom K1 Kannada SentencePiece tokenizer")
    parser.add_argument("--sangraha", default=paths.sangraha_path)
    parser.add_argument("--wiki", default=paths.wiki_path)
    parser.add_argument("--out-dir", default=paths.tokenizer_output_dir)
    parser.add_argument("--sample-size", type=int, default=1_000_000)
    parser.add_argument("--vocab-size", type=int, default=24000)
    parser.add_argument("--max-sentence-length", type=int, default=4192)
    parser.add_argument("--held-out-size", type=int, default=5000)
    parser.add_argument("--force", action="store_true", help="Retrain even if model already exists")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model_prefix = os.path.join(args.out_dir, "kannada_k1_tokenizer")
    model_path = f"{model_prefix}.model"

    if not args.force and os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        _log(f"[SKIP] Existing K1 tokenizer found -> {model_path}. Using it (pass --force to retrain).")
        return

    if not os.path.exists(args.sangraha):
        raise FileNotFoundError(f"Sangraha source file not found: {args.sangraha}")

    merged_path = os.path.join(args.out_dir, "kannada_merged_clean.txt")
    sample_path = os.path.join(args.out_dir, "kannada_sample.txt")

    sources = [args.sangraha, args.wiki]
    merge_and_dedupe(sources, merged_path)
    reservoir_sample(merged_path, sample_path, args.sample_size)
    train_sentencepiece(sample_path, model_prefix, args.vocab_size, args.max_sentence_length)
    evaluate_heldout_fertility(f"{model_prefix}.model", sample_path, sources, args.held_out_size)


if __name__ == "__main__":
    main()
