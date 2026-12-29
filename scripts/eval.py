"""
Evaluation & Comparison Script
==============================
1. Print model size / parameter breakdown
2. Evaluate a checkpoint on validation data (loss, PPL, accuracy, router/switch acc)
3. Compare multiple saved *_summary.json runs side-by-side

Usage:
    python -m scripts.eval --report-params --variant routed
    python -m scripts.eval --ckpt checkpoints/routed/step500.pt --variant routed
    python -m scripts.eval --compare logs/baseline_summary.json logs/routed_bert_k1_summary.json
"""

import argparse
import torch
from torch.utils.data import DataLoader

from config.model_config import ModelConfig
from config.paths import PathConfig
from models.model import build_model
from models.tokenizer import BaselineBertTokenizer, KannadaBertTokenizer
from scripts.data_utils import PreTokenizedDataset, make_collate_fn, normalize_examples
from scripts.metrics import evaluate_loader, print_comparison_table


def _human(n: float) -> str:
    for unit in ("", "K", "M", "B"):
        if abs(n) < 1000:
            return f"{n:.2f}{unit}"
        n /= 1000
    return f"{n:.2f}T"


def print_param_report(model, variant: str) -> None:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 64)
    print(f"MODEL SIZE REPORT ({variant})")
    print("=" * 64)
    print(f"  Total params     : {total:,} ({_human(total)})")
    print(f"  Trainable params : {trainable:,} ({_human(trainable)})")
    for name, mod in (("embedding", model.embedding), ("trunk", model.trunk), ("output_head", model.output_head)):
        p = sum(x.numel() for x in mod.parameters())
        print(f"  {name:<16} : {p:>14,} ({100.0 * p / total:.2f}%)")
    print("=" * 64)


def main():
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Evaluate or compare Kannada-English models")
    parser.add_argument("--variant", choices=["routed", "baseline"], default="routed")
    parser.add_argument("--ckpt", default=None, help="Checkpoint .pt path to evaluate")
    parser.add_argument("--data-file", default=paths.tokenized_file)
    parser.add_argument("--k1-model", default=paths.k1_model_path)
    parser.add_argument("--report-params", action="store_true")
    parser.add_argument("--compare", nargs="+", default=None, help="Paths to *_summary.json files")
    args = parser.parse_args()

    if args.compare:
        print_comparison_table(args.compare)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m_cfg = ModelConfig(variant=args.variant)

    if args.variant == "routed":
        tok = KannadaBertTokenizer(bert_model_name=paths.bert_model_name, k1_model_path=args.k1_model)
        model = build_model(
            "routed",
            bert_vocab_size=tok.bert_vocab_size,
            k1_vocab_size=tok.k1_vocab_size,
            cfg=m_cfg,
            eos_token_id=tok.eos_token_id,
        )
    else:
        tok = BaselineBertTokenizer(bert_model_name=paths.baseline_model_name)
        model = build_model(
            "baseline",
            bert_vocab_size=tok.bert_vocab_size,
            cfg=m_cfg,
            eos_token_id=tok.eos_token_id,
        )

    if args.report_params:
        print_param_report(model, args.variant)

    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location=device)
        model.embedding.load_state_dict(ckpt["embedding"])
        model.trunk.load_state_dict(ckpt["trunk"])
        model.output_head.load_state_dict(ckpt["output_head"])
        model.to(device).eval()

        raw = torch.load(args.data_file)
        routed_tok = tok if args.variant == "routed" else KannadaBertTokenizer(
            bert_model_name=paths.bert_model_name, k1_model_path=args.k1_model
        )
        examples = normalize_examples(
            raw["examples"],
            variant=args.variant,
            routed_tok=routed_tok,
            baseline_tok=tok if args.variant == "baseline" else None,
        )
        loader = DataLoader(
            PreTokenizedDataset(examples),
            batch_size=16,
            shuffle=False,
            collate_fn=make_collate_fn(tok.eos_token_id, tok.pad_token_id),
        )
        metrics = evaluate_loader(model, loader, args.variant, device)
        print(f"\n[EVAL] {args.variant} @ {args.ckpt}:")
        for k, v in metrics.items():
            print(f"  {k:<16}: {v:.4f}")


if __name__ == "__main__":
    main()
