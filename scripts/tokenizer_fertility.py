"""
Tokenizer Fertility & Compression Benchmark
===========================================
Compares KannadaBertTokenizer (bert-base-cased + K1) and optionally
KannadaQwenTokenizer (Qwen + K1) against unified baseline tokenizers
(default: sarvamai/sarvam-1) on curated EN/KN word, sentence, dialogue,
and code-mixed splits in data/fertility/.

Usage:
    python -m scripts.tokenizer_fertility
    python -m scripts.tokenizer_fertility --include-qwen --kn-corpus data/raw/sangraha_kannada_clean.txt
"""

import argparse
import json
import os
import statistics
from pathlib import Path

from config.paths import PathConfig
from models.tokenizer import BaselineBertTokenizer, KannadaBertTokenizer


def _load_lines(path: str, limit: int | None = None) -> list[str]:
    if not os.path.exists(path):
        return []
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
                if limit is not None and len(lines) >= limit:
                    break
    return lines


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
    return float(sorted_vals[idx])


def _score_split(samples: list[str], encode_fn) -> dict:
    counts = [len(encode_fn(s)) for s in samples]
    word_count = sum(max(1, len(s.split())) for s in samples)
    total_tok = sum(counts)
    sorted_c = sorted(counts)
    return {
        "n_samples": len(samples),
        "total_words": word_count,
        "total_tokens": total_tok,
        "mean_per_unit": round(total_tok / max(1, len(samples)), 4),
        "median_per_unit": round(statistics.median(sorted_c), 4) if sorted_c else 0.0,
        "p90_per_unit": _percentile(sorted_c, 0.90),
        "min_per_unit": sorted_c[0] if sorted_c else 0,
        "max_per_unit": sorted_c[-1] if sorted_c else 0,
        "tok_per_word": round(total_tok / max(1, word_count), 4),
    }


def main():
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Benchmark tokenizer fertility on EN/KN/mixed splits")
    parser.add_argument("--data-dir", default="data/fertility")
    parser.add_argument("--k1-model", default=paths.k1_model_path)
    parser.add_argument("--bert-model", default=paths.bert_model_name)
    parser.add_argument("--baseline-model", default=paths.baseline_model_name)
    parser.add_argument("--include-qwen", action="store_true", help="Also evaluate KannadaQwenTokenizer")
    parser.add_argument("--qwen-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--kn-corpus", default=None, help="Optional extra Kannada corpus file")
    parser.add_argument("--corpus-lines", type=int, default=2500)
    parser.add_argument("--out-json", default=os.path.join(paths.log_dir, "fertility_summary.json"))
    args = parser.parse_args()

    routed_tok = KannadaBertTokenizer(bert_model_name=args.bert_model, k1_model_path=args.k1_model)
    base_tok = BaselineBertTokenizer(bert_model_name=args.baseline_model)

    tokenizers: list[tuple[str, object]] = [
        ("routed_bert_k1", lambda s: routed_tok.encode(s, return_tags=False)),
        (f"baseline ({args.baseline_model})", lambda s: base_tok.encode(s, return_tags=False)),
    ]

    if args.include_qwen:
        from models.next_v2_tokenizer import KannadaQwenTokenizer

        qwen_tok = KannadaQwenTokenizer(qwen_model_name=args.qwen_model, k1_model_path=args.k1_model)
        tokenizers.append(("routed_qwen_k1", lambda s: qwen_tok.encode(s, return_tags=False)))

    splits = [
        ("en_words", os.path.join(args.data_dir, "en_words.txt"), None),
        ("kn_words", os.path.join(args.data_dir, "kn_words.txt"), None),
        ("en_sentences", os.path.join(args.data_dir, "en_sentences.txt"), None),
        ("kn_sentences", os.path.join(args.data_dir, "kn_sentences.txt"), None),
        ("mixed_sentences", os.path.join(args.data_dir, "mixed_sentences.txt"), None),
    ]
    if args.kn_corpus and os.path.exists(args.kn_corpus):
        splits.append(("kn_corpus", args.kn_corpus, args.corpus_lines))

    results: dict[str, dict] = {}
    for split_name, path, limit in splits:
        samples = _load_lines(path, limit=limit)
        if not samples:
            continue
        results[split_name] = {}
        print("\n" + "=" * 78)
        print(f"SPLIT: {split_name} (n={len(samples)})")
        print("=" * 78)
        print(f"{'Tokenizer':<34} {'Total Tok':>10} {'Mean/Unit':>10} {'Tok/Word':>10} {'p90':>7}")
        print("-" * 78)
        for tok_name, enc_fn in tokenizers:
            stats = _score_split(samples, enc_fn)
            results[split_name][tok_name] = stats
            print(
                f"{tok_name:<34} {stats['total_tokens']:>10,} "
                f"{stats['mean_per_unit']:>10.3f} {stats['tok_per_word']:>10.3f} {stats['p90_per_unit']:>7.1f}"
            )

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Fertility summary -> {args.out_json}")


if __name__ == "__main__":
    main()
