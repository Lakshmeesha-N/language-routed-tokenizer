"""Rich metrics computation, JSONL/CSV/JSON logging, and baseline-vs-routed comparison."""

import csv
import json
import math
import os
import time
import torch
import torch.nn.functional as F


def _safe_ppl(loss_val: float | None) -> float | None:
    if loss_val is None:
        return None
    return math.exp(min(loss_val, 20.0))


def _safe_bpb(loss_val: float | None, n_tokens: float, n_bytes: float) -> float | None:
    if loss_val is None or n_tokens <= 0 or n_bytes <= 0:
        return None
    return (loss_val * n_tokens) / (n_bytes * math.log(2.0))


@torch.no_grad()
def compute_batch_metrics(
    variant: str,
    outputs: dict[str, torch.Tensor],
    input_tags: torch.Tensor,
    target_ids: torch.Tensor,
    target_tags: torch.Tensor,
    n_bytes: float | None = None,
    en_bytes: float | None = None,
    kn_bytes: float | None = None,
) -> dict[str, float]:
    """Compute token-level accuracy, per-language loss/PPL, and router diagnostics."""
    valid = target_ids != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return {}

    metrics: dict[str, float] = {"n_tokens": float(n_valid)}

    if variant == "baseline":
        logits = outputs["logits"].float()
        preds = logits.argmax(dim=-1)
        correct = int((preds[valid] == target_ids[valid]).sum().item())
        top5 = logits[valid].topk(min(5, logits.size(-1)), dim=-1).indices
        top5_correct = int((top5 == target_ids[valid].unsqueeze(-1)).any(dim=-1).sum().item())
        loss_val = F.cross_entropy(logits[valid], target_ids[valid]).item()

        metrics["lm_loss"] = loss_val
        metrics["ppl"] = _safe_ppl(loss_val) or 0.0
        bpb = _safe_bpb(loss_val, n_valid, n_bytes or 0.0)
        if bpb is not None:
            metrics["bpb"] = bpb
            metrics["n_bytes"] = float(n_bytes)
        metrics["token_acc"] = correct / n_valid
        metrics["top5_acc"] = top5_correct / n_valid

        is_k1 = target_tags == 1
        en_mask = valid & (~is_k1)
        kn_mask = valid & is_k1
        if en_mask.any():
            n_en = int(en_mask.sum().item())
            en_loss = F.cross_entropy(logits[en_mask], target_ids[en_mask]).item()
            en_ok = int((preds[en_mask] == target_ids[en_mask]).sum().item())
            metrics["en_tokens"] = float(n_en)
            metrics["en_loss"] = en_loss
            metrics["en_ppl"] = _safe_ppl(en_loss) or 0.0
            metrics["en_acc"] = en_ok / n_en
            en_bpb = _safe_bpb(en_loss, n_en, en_bytes or 0.0)
            if en_bpb is not None:
                metrics["en_bpb"] = en_bpb
                metrics["en_bytes"] = float(en_bytes)
        if kn_mask.any():
            n_kn = int(kn_mask.sum().item())
            kn_loss = F.cross_entropy(logits[kn_mask], target_ids[kn_mask]).item()
            kn_ok = int((preds[kn_mask] == target_ids[kn_mask]).sum().item())
            metrics["kn_tokens"] = float(n_kn)
            metrics["kn_loss"] = kn_loss
            metrics["kn_ppl"] = _safe_ppl(kn_loss) or 0.0
            metrics["kn_acc"] = kn_ok / n_kn
            kn_bpb = _safe_bpb(kn_loss, n_kn, kn_bytes or 0.0)
            if kn_bpb is not None:
                metrics["kn_bpb"] = kn_bpb
                metrics["kn_bytes"] = float(kn_bytes)
        return metrics

    # Routed variant
    bert_logits = outputs["bert_logits"].float()
    k1_logits = outputs["k1_logits"].float()
    router_logits = outputs["router_logits"].float()

    is_k1 = target_tags == 1
    en_mask = valid & (~is_k1)
    kn_mask = valid & is_k1

    total_ce = 0.0
    total_correct = 0
    total_top5 = 0

    if en_mask.any():
        n_en = int(en_mask.sum().item())
        en_loss = F.cross_entropy(bert_logits[en_mask], target_ids[en_mask]).item()
        en_correct = int((bert_logits[en_mask].argmax(dim=-1) == target_ids[en_mask]).sum().item())
        en_top5 = bert_logits[en_mask].topk(min(5, bert_logits.size(-1)), dim=-1).indices
        en_top5_ok = int((en_top5 == target_ids[en_mask].unsqueeze(-1)).any(dim=-1).sum().item())

        metrics["en_tokens"] = float(n_en)
        metrics["frac_en"] = n_en / n_valid
        metrics["en_loss"] = en_loss
        metrics["en_ppl"] = _safe_ppl(en_loss) or 0.0
        metrics["en_acc"] = en_correct / n_en
        en_bpb = _safe_bpb(en_loss, n_en, en_bytes or 0.0)
        if en_bpb is not None:
            metrics["en_bpb"] = en_bpb
            metrics["en_bytes"] = float(en_bytes)
        total_ce += en_loss * n_en
        total_correct += en_correct
        total_top5 += en_top5_ok

    if kn_mask.any():
        n_kn = int(kn_mask.sum().item())
        kn_loss = F.cross_entropy(k1_logits[kn_mask], target_ids[kn_mask]).item()
        kn_correct = int((k1_logits[kn_mask].argmax(dim=-1) == target_ids[kn_mask]).sum().item())
        kn_top5 = k1_logits[kn_mask].topk(min(5, k1_logits.size(-1)), dim=-1).indices
        kn_top5_ok = int((kn_top5 == target_ids[kn_mask].unsqueeze(-1)).any(dim=-1).sum().item())

        metrics["kn_tokens"] = float(n_kn)
        metrics["frac_kn"] = n_kn / n_valid
        metrics["kn_loss"] = kn_loss
        metrics["kn_ppl"] = _safe_ppl(kn_loss) or 0.0
        metrics["kn_acc"] = kn_correct / n_kn
        kn_bpb = _safe_bpb(kn_loss, n_kn, kn_bytes or 0.0)
        if kn_bpb is not None:
            metrics["kn_bpb"] = kn_bpb
            metrics["kn_bytes"] = float(kn_bytes)
        total_ce += kn_loss * n_kn
        total_correct += kn_correct
        total_top5 += kn_top5_ok

    lm_loss = total_ce / n_valid
    metrics["lm_loss"] = lm_loss
    metrics["ppl"] = _safe_ppl(lm_loss) or 0.0
    bpb = _safe_bpb(lm_loss, n_valid, n_bytes or 0.0)
    if bpb is not None:
        metrics["bpb"] = bpb
        metrics["n_bytes"] = float(n_bytes)
    metrics["token_acc"] = total_correct / n_valid
    metrics["top5_acc"] = total_top5 / n_valid

    # Router accuracy, confidence & code-switch boundary accuracy
    r_probs = F.softmax(router_logits, dim=-1)
    r_preds = r_probs.argmax(dim=-1)
    r_conf = r_probs.max(dim=-1).values

    metrics["router_acc"] = int((r_preds[valid] == target_tags[valid]).sum().item()) / n_valid
    metrics["router_mean_conf"] = float(r_conf[valid].mean().item())
    metrics["router_p_en"] = float(r_probs[..., 0][valid].mean().item())
    metrics["router_p_kn"] = float(r_probs[..., 1][valid].mean().item())

    switch_mask = valid & (target_tags != input_tags)
    n_switch = int(switch_mask.sum().item())
    if n_switch > 0:
        sw_correct = int((r_preds[switch_mask] == target_tags[switch_mask]).sum().item())
        metrics["switch_tokens"] = float(n_switch)
        metrics["switch_acc"] = sw_correct / n_switch

    return metrics


@torch.no_grad()
def evaluate_loader(model, loader, variant: str, device, max_batches: int | None = None) -> dict[str, float]:
    """Run validation pass (optionally capped at max_batches) and aggregate metrics."""
    was_training = model.training
    model.eval()

    totals: dict[str, float] = {}
    counts: dict[str, float] = {}

    def _add(key: str, val: float, weight: float):
        totals[key] = totals.get(key, 0.0) + val * weight
        counts[key] = counts.get(key, 0.0) + weight

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        input_tags = batch["input_tags"].to(device)
        target_ids = batch["target_ids"].to(device)
        target_tags = batch["target_tags"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(input_ids, input_tags, attention_mask=attention_mask)
        bm = compute_batch_metrics(
            variant,
            outputs,
            input_tags,
            target_ids,
            target_tags,
            n_bytes=batch.get("n_bytes"),
            en_bytes=batch.get("en_bytes"),
            kn_bytes=batch.get("kn_bytes"),
        )
        if not bm:
            continue

        n_tok = bm["n_tokens"]
        for k in ("lm_loss", "token_acc", "top5_acc", "router_acc", "router_mean_conf", "router_p_en", "router_p_kn"):
            if k in bm:
                _add(k, bm[k], n_tok)

        if "n_bytes" in bm:
            totals["n_bytes"] = totals.get("n_bytes", 0.0) + bm["n_bytes"]
        if "en_bytes" in bm:
            totals["en_bytes"] = totals.get("en_bytes", 0.0) + bm["en_bytes"]
        if "kn_bytes" in bm:
            totals["kn_bytes"] = totals.get("kn_bytes", 0.0) + bm["kn_bytes"]

        if "en_tokens" in bm:
            _add("en_loss", bm["en_loss"], bm["en_tokens"])
            _add("en_acc", bm["en_acc"], bm["en_tokens"])
        if "kn_tokens" in bm:
            _add("kn_loss", bm["kn_loss"], bm["kn_tokens"])
            _add("kn_acc", bm["kn_acc"], bm["kn_tokens"])
        if "switch_tokens" in bm:
            _add("switch_acc", bm["switch_acc"], bm["switch_tokens"])

    if was_training:
        model.train()

    agg = {k: totals[k] / max(counts[k], 1.0) for k in counts}
    if "lm_loss" in agg:
        agg["ppl"] = _safe_ppl(agg["lm_loss"]) or 0.0
        bpb = _safe_bpb(agg["lm_loss"], counts.get("lm_loss", 0.0), totals.get("n_bytes", 0.0))
        if bpb is not None:
            agg["bpb"] = bpb
    if "en_loss" in agg:
        agg["en_ppl"] = _safe_ppl(agg["en_loss"]) or 0.0
        en_bpb = _safe_bpb(agg["en_loss"], counts.get("en_loss", 0.0), totals.get("en_bytes", 0.0))
        if en_bpb is not None:
            agg["en_bpb"] = en_bpb
    if "kn_loss" in agg:
        agg["kn_ppl"] = _safe_ppl(agg["kn_loss"]) or 0.0
        kn_bpb = _safe_bpb(agg["kn_loss"], counts.get("kn_loss", 0.0), totals.get("kn_bytes", 0.0))
        if kn_bpb is not None:
            agg["kn_bpb"] = kn_bpb
    agg["total_tokens"] = counts.get("lm_loss", 0.0)
    return agg


class MetricsLogger:
    """Writes rich JSONL, CSV, and run-level summary JSON for comparison."""

    CSV_FIELDS = [
        "timestamp", "run_name", "variant", "split", "epoch", "step",
        "total_loss", "lm_loss", "router_loss", "ppl", "bpb", "token_acc", "top5_acc",
        "en_loss", "en_ppl", "en_bpb", "en_acc", "kn_loss", "kn_ppl", "kn_bpb", "kn_acc",
        "router_acc", "switch_acc", "router_mean_conf", "router_p_en", "router_p_kn",
        "n_tokens", "tokens_per_sec", "lr", "grad_norm", "gpu_mem_mb", "elapsed_sec",
    ]

    def __init__(self, log_dir: str, run_name: str, variant: str):
        os.makedirs(log_dir, exist_ok=True)
        self.run_name = run_name
        self.variant = variant
        self.jsonl_path = os.path.join(log_dir, f"{run_name}_metrics.jsonl")
        self.csv_path = os.path.join(log_dir, f"{run_name}_metrics.csv")
        self.summary_path = os.path.join(log_dir, f"{run_name}_summary.json")

        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writeheader()

    def log_step(self, step: int, split: str, metrics: dict[str, float], epoch: int = 0) -> None:
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_name": self.run_name,
            "variant": self.variant,
            "split": split,
            "epoch": epoch,
            "step": step,
            **metrics,
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            row = {k: record.get(k, "") for k in self.CSV_FIELDS}
            csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writerow(row)

    def save_summary(self, summary: dict) -> str:
        payload = {
            "run_name": self.run_name,
            "variant": self.variant,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **summary,
        }
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return self.summary_path


def print_comparison_table(summary_paths: list[str]) -> None:
    """Print a side-by-side comparison table from saved *_summary.json files."""
    runs = []
    for path in summary_paths:
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))

    if not runs:
        print("No summary files provided.")
        return

    keys = [
        ("variant", "Variant"),
        ("total_params", "Params"),
        ("total_time_sec", "Train Time (s)"),
        ("peak_gpu_mem_mb", "Peak VRAM (MB)"),
        ("best_val_lm_loss", "Best Val Loss"),
        ("val_lm_loss", "Final Val Loss"),
        ("val_ppl", "Final Val PPL"),
        ("val_bpb", "Final Val BPB"),
        ("val_token_acc", "Val Top-1 Acc"),
        ("val_top5_acc", "Val Top-5 Acc"),
        ("val_en_loss", "EN Val Loss"),
        ("val_en_ppl", "EN PPL"),
        ("val_en_bpb", "EN BPB"),
        ("val_en_acc", "EN Val Acc"),
        ("val_kn_loss", "KN Val Loss"),
        ("val_kn_ppl", "KN PPL"),
        ("val_kn_bpb", "KN BPB"),
        ("val_kn_acc", "KN Val Acc"),
        ("val_router_acc", "Router Acc"),
        ("val_switch_acc", "Switch Acc"),
        ("val_router_mean_conf", "Router Conf"),
    ]

    print("\n" + "=" * 96)
    print("BASELINE vs. LANGUAGE-ROUTED MODEL COMPARISON")
    print("=" * 96)
    header = f"{'Metric':<20}" + "".join(f"{r.get('run_name', 'run'):>24}" for r in runs)
    print(header)
    print("-" * len(header))

    for key, label in keys:
        row = f"{label:<20}"
        for r in runs:
            val = r.get(key)
            if val is None:
                s = "-"
            elif isinstance(val, int):
                s = f"{val:,}"
            elif isinstance(val, float):
                s = f"{val:.2%}" if ("acc" in key or "conf" in key) else f"{val:.4f}"
            else:
                s = str(val)
            row += f"{s:>24}"
        print(row)
    print("=" * 96)
