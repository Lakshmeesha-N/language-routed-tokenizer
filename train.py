"""
Training Entry Point (Language-Routed vs. Normal Baseline)
==========================================================
Supports both variants on the exact same train/val split and logs all
accuracy, loss, perplexity, and router metrics for side-by-side comparison.

Usage:
    python train.py --variant routed --run-name routed_v1
    python train.py --variant baseline --run-name baseline_v1
    accelerate launch --config_file ds_config.yaml train.py --variant routed
"""

import argparse
import contextlib
import gc
import math
import os
import time

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from config.model_config import ModelConfig
from config.paths import PathConfig
from config.train_config import TrainConfig
from models.model import build_model
from models.tokenizer import BaselineBertTokenizer, KannadaBertTokenizer
from scripts.data_utils import (
    PreTokenizedDataset,
    TokenBudgetBatchSampler,
    make_collate_fn,
    normalize_examples,
    split_train_val,
)
from scripts.metrics import MetricsLogger, compute_batch_metrics, evaluate_loader
from scripts.train_utils import (
    compute_loss_for_variant,
    load_checkpoint,
    print_preview,
    ranks_agree_skip,
    safe_barrier,
    save_checkpoint,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def parse_args():
    paths = PathConfig()
    t_cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Train Kannada-English Routed or Baseline LM")
    parser.add_argument("--variant", choices=["routed", "baseline"], default="routed")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--tokenized-file", default=paths.tokenized_file)
    parser.add_argument("--k1-model", default=paths.k1_model_path)
    parser.add_argument("--checkpoint-dir", default=paths.checkpoint_dir)
    parser.add_argument("--log-dir", default=paths.log_dir)
    parser.add_argument("--resume-from", default=paths.resume_from, help="Checkpoint .pt file or folder")
    parser.add_argument("--restore-state", action="store_true", help="Also restore optimizer & scheduler state")
    parser.add_argument("--epochs", type=int, default=t_cfg.epochs)
    parser.add_argument("--lr", type=float, default=t_cfg.learning_rate)
    parser.add_argument("--target-tokens", type=int, default=t_cfg.target_tokens)
    parser.add_argument("--max-seq-len", type=int, default=t_cfg.max_seq_len)
    parser.add_argument("--grad-accum", type=int, default=t_cfg.grad_accum_steps)
    parser.add_argument("--val-split", type=float, default=t_cfg.val_split)
    parser.add_argument("--num-workers", type=int, default=t_cfg.num_workers)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = PathConfig()
    m_cfg = ModelConfig(variant=args.variant, max_seq_len=args.max_seq_len)
    t_cfg = TrainConfig(
        run_name=args.run_name or f"{args.variant}_run",
        epochs=args.epochs,
        learning_rate=args.lr,
        target_tokens=args.target_tokens,
        max_seq_len=args.max_seq_len,
        grad_accum_steps=args.grad_accum,
        val_split=args.val_split,
        num_workers=args.num_workers,
        restore_optimizer=args.restore_state or t_cfg.restore_optimizer,
        restore_scheduler=args.restore_state or t_cfg.restore_scheduler,
    )
    ckpt_dir = os.path.join(args.checkpoint_dir, t_cfg.run_name)

    accelerator = Accelerator(
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
    )

    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    # ---- Tokenizer & Model ----
    routed_tok = KannadaBertTokenizer(bert_model_name=paths.bert_model_name, k1_model_path=args.k1_model)
    if args.variant == "routed":
        tok = routed_tok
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

    assert tok.pad_token_id is not None, "BERT tokenizer is missing a pad token."
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if accelerator.is_main_process:
        print(
            f"[RUN] name={t_cfg.run_name} variant={args.variant} params={total_params:,} | "
            f"target_tokens={t_cfg.target_tokens} grad_accum={t_cfg.grad_accum_steps} "
            f"lr={t_cfg.learning_rate:.1e} wd={t_cfg.weight_decay} dropout={m_cfg.dropout} "
            f"clip={t_cfg.max_grad_norm}"
        )

    # ---- Data ----
    raw_data = torch.load(args.tokenized_file)
    all_examples = normalize_examples(
        raw_data["examples"],
        max_seq_len=t_cfg.max_seq_len,
        variant=args.variant,
        routed_tok=routed_tok,
        baseline_tok=tok if args.variant == "baseline" else None,
    )
    train_examples, val_examples = split_train_val(all_examples, val_split=t_cfg.val_split, seed=t_cfg.seed)

    collate_fn = make_collate_fn(tok.eos_token_id, tok.pad_token_id)
    train_sampler = TokenBudgetBatchSampler(
        [ex["length"] for ex in train_examples],
        target_tokens=t_cfg.target_tokens,
        shuffle=True,
        seed=t_cfg.seed,
        num_replicas=world_size,
        rank=rank,
    )
    loader_kwargs = dict(
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=t_cfg.num_workers,
        pin_memory=True,
    )
    if t_cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(PreTokenizedDataset(train_examples), **loader_kwargs)
    if val_examples:
        val_sampler = TokenBudgetBatchSampler(
            [ex["length"] for ex in val_examples],
            target_tokens=t_cfg.target_tokens,
            shuffle=True,
            seed=t_cfg.seed,
            num_replicas=1,
            rank=0,
        )
        val_loader = DataLoader(PreTokenizedDataset(val_examples), batch_sampler=val_sampler, collate_fn=collate_fn)
    else:
        val_loader = None

    optimizer = torch.optim.AdamW(
        [{"params": trainable_params, "lr": t_cfg.learning_rate}],
        weight_decay=t_cfg.weight_decay,
        foreach=False,
    )
    model, optimizer = accelerator.prepare(model, optimizer)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / t_cfg.grad_accum_steps))
    total_steps = max(1, steps_per_epoch * t_cfg.epochs)
    warmup_steps = t_cfg.warmup_steps
    if accelerator.is_main_process:
        print(f"[SCHED] total_steps={total_steps} warmup_steps={warmup_steps} steps_per_epoch={steps_per_epoch}")
    scheduler = accelerator.prepare(
        get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    )

    global_step = load_checkpoint(
        accelerator,
        model,
        optimizer,
        scheduler,
        args.resume_from,
        accelerator.device,
        restore_optimizer=t_cfg.restore_optimizer,
        restore_scheduler=t_cfg.restore_scheduler,
    )
    sched_step = 0
    logger = MetricsLogger(args.log_dir, t_cfg.run_name, args.variant) if accelerator.is_main_process else None

    if accelerator.is_main_process:
        print(f"\n[PREVIEW @ step {global_step}]")
        print_preview(
            accelerator.unwrap_model(model),
            tok,
            t_cfg.preview_prompts,
            accelerator.device,
            variant=args.variant,
            topk=t_cfg.preview_topk,
        )

    model.train()
    last_val_metrics: dict[str, float] = {}
    best_val_loss = float("inf")
    best_val_step = global_step
    run_start_t = time.time()
    win_start_t = run_start_t
    win_tokens = 0
    last_grad_norm = 0.0

    try:
        num_batches = len(train_loader)
        start_epoch = min(t_cfg.epochs, global_step // max(1, num_batches))
        for epoch in range(start_epoch, t_cfg.epochs):
            try:
                pbar = tqdm(
                    train_loader,
                    desc=f"epoch {epoch + 1}/{t_cfg.epochs}",
                    unit="batch",
                    disable=not accelerator.is_main_process,
                )
                for batch_idx, batch in enumerate(pbar):
                    batch = {
                        k: v.to(accelerator.device, non_blocking=True) if torch.is_tensor(v) else v
                        for k, v in batch.items()
                    }
                    is_last_batch = batch_idx == num_batches - 1
                    sync_now = ((batch_idx + 1) % t_cfg.grad_accum_steps == 0) or is_last_batch
                    accum_ctx = (
                        model.no_sync()
                        if (accelerator.use_distributed and not sync_now)
                        else contextlib.nullcontext()
                    )
                    local_oom = False
                    output = lm_loss = router_loss = total_loss = None
                    try:
                        with accum_ctx:
                            output = model(
                                batch["input_ids"],
                                batch["input_tags"],
                                attention_mask=batch["attention_mask"],
                            )
                            total_loss, lm_loss, router_loss = compute_loss_for_variant(
                                args.variant,
                                output,
                                batch["target_ids"],
                                batch["target_tags"],
                                router_loss_weight=m_cfg.router_loss_weight,
                            )
                            if not torch.isfinite(total_loss):
                                raise FloatingPointError(f"Non-finite loss: {total_loss.item()}")
                            accelerator.backward(total_loss / t_cfg.grad_accum_steps)
                    except Exception as e:
                        local_oom = True
                        if accelerator.is_main_process:
                            print(f"[STEP-ERROR] step {global_step}: {type(e).__name__}: {e}")

                    if ranks_agree_skip(accelerator, local_oom):
                        optimizer.zero_grad(set_to_none=True)
                        del output, lm_loss, router_loss, total_loss
                        gc.collect()
                        torch.cuda.empty_cache()
                        global_step += 1
                        continue

                    if sync_now:
                        gn = accelerator.clip_grad_norm_(trainable_params, t_cfg.max_grad_norm)
                        last_grad_norm = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                        optimizer.step()
                        if sched_step < total_steps:
                            scheduler.step()
                        sched_step += 1
                        optimizer.zero_grad(set_to_none=True)

                    win_tokens += int((batch["target_ids"] != -100).sum().item())

                    if accelerator.is_main_process and global_step % t_cfg.log_every == 0:
                        now = time.time()
                        dt = max(now - win_start_t, 1e-6)
                        bm = compute_batch_metrics(
                            args.variant,
                            output,
                            batch["input_tags"],
                            batch["target_ids"],
                            batch["target_tags"],
                            n_bytes=batch.get("n_bytes"),
                            en_bytes=batch.get("en_bytes"),
                            kn_bytes=batch.get("kn_bytes"),
                        )
                        bm["total_loss"] = float(total_loss.item())
                        bm["router_loss"] = float(router_loss.item())
                        bm["lr"] = optimizer.param_groups[0]["lr"]
                        bm["grad_norm"] = last_grad_norm
                        bm["tokens_per_sec"] = win_tokens / dt
                        bm["elapsed_sec"] = now - run_start_t
                        bm["gpu_mem_mb"] = (
                            torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                        )
                        logger.log_step(global_step, "train", bm, epoch=epoch + 1)
                        win_start_t = now
                        win_tokens = 0

                        extra = (
                            f" r_acc={bm.get('router_acc', 0):.2%} conf={bm.get('router_mean_conf', 0):.2f}"
                            if args.variant == "routed"
                            else ""
                        )
                        pbar.set_postfix(
                            lm=f"{bm.get('lm_loss', 0.0):.3f}",
                            ppl=f"{bm.get('ppl', 0.0):.1f}",
                            acc=f"{bm.get('token_acc', 0.0):.2%}",
                            tok_s=f"{bm['tokens_per_sec']:.0f}",
                        )
                        print(
                            f"[step {global_step}] ep={epoch + 1} loss={bm['total_loss']:.4f} "
                            f"lm={bm.get('lm_loss', 0):.4f} ppl={bm.get('ppl', 0):.2f} bpb={bm.get('bpb', 0):.3f} "
                            f"acc={bm.get('token_acc', 0):.2%} top5={bm.get('top5_acc', 0):.2%}"
                            f"{extra} | gnorm={last_grad_norm:.2f} lr={bm['lr']:.2e} "
                            f"tok/s={bm['tokens_per_sec']:.0f} mem={bm['gpu_mem_mb']:.0f}MB"
                        )

                    if val_loader is not None and global_step > 0 and global_step % t_cfg.eval_every == 0:
                        if accelerator.is_main_process:
                            last_val_metrics = evaluate_loader(
                                accelerator.unwrap_model(model),
                                val_loader,
                                args.variant,
                                accelerator.device,
                                max_batches=t_cfg.eval_max_batches,
                            )
                            last_val_metrics["elapsed_sec"] = time.time() - run_start_t
                            if last_val_metrics.get("lm_loss", float("inf")) < best_val_loss:
                                best_val_loss = last_val_metrics["lm_loss"]
                                best_val_step = global_step
                            logger.log_step(global_step, "val", last_val_metrics, epoch=epoch + 1)
                            print(
                                f"\n[VAL @ step {global_step}] loss={last_val_metrics.get('lm_loss', 0):.4f} "
                                f"ppl={last_val_metrics.get('ppl', 0):.2f} bpb={last_val_metrics.get('bpb', 0):.3f} "
                                f"acc={last_val_metrics.get('token_acc', 0):.2%} "
                                f"top5={last_val_metrics.get('top5_acc', 0):.2%} "
                                f"| en(loss={last_val_metrics.get('en_loss', 0):.4f} ppl={last_val_metrics.get('en_ppl', 0):.2f} bpb={last_val_metrics.get('en_bpb', 0):.3f} acc={last_val_metrics.get('en_acc', 0):.2%}) "
                                f"kn(loss={last_val_metrics.get('kn_loss', 0):.4f} ppl={last_val_metrics.get('kn_ppl', 0):.2f} bpb={last_val_metrics.get('kn_bpb', 0):.3f} acc={last_val_metrics.get('kn_acc', 0):.2%})"
                                + (
                                    f" | r_acc={last_val_metrics.get('router_acc', 0):.2%} "
                                    f"sw_acc={last_val_metrics.get('switch_acc', 0):.2%}"
                                    if args.variant == "routed"
                                    else ""
                                )
                            )
                        safe_barrier(accelerator, tag=f"val-{global_step}")

                    if global_step > 0 and global_step % t_cfg.save_every == 0:
                        save_checkpoint(
                            accelerator,
                            model,
                            optimizer,
                            scheduler,
                            global_step,
                            args.tokenized_file,
                            os.path.join(ckpt_dir, f"step{global_step}.pt"),
                            variant=args.variant,
                            keep_last_n=t_cfg.keep_last_n_ckpts,
                        )
                        safe_barrier(accelerator, tag=f"save-{global_step}")

                    global_step += 1
                    if global_step % 20 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()
            except Exception as epoch_err:
                if accelerator.is_main_process:
                    print(f"[EPOCH-ERROR] epoch {epoch + 1} failed: {type(epoch_err).__name__}: {epoch_err}")
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                save_checkpoint(
                    accelerator,
                    model,
                    optimizer,
                    scheduler,
                    global_step,
                    args.tokenized_file,
                    os.path.join(ckpt_dir, f"step{global_step}.pt"),
                    variant=args.variant,
                    keep_last_n=t_cfg.keep_last_n_ckpts,
                )

            safe_barrier(accelerator, tag=f"epoch{epoch}-end")
    finally:
        save_checkpoint(
            accelerator,
            model,
            optimizer,
            scheduler,
            global_step,
            args.tokenized_file,
            os.path.join(ckpt_dir, f"step{global_step}.pt"),
            variant=args.variant,
            keep_last_n=t_cfg.keep_last_n_ckpts,
        )
        if accelerator.is_main_process and val_loader is not None:
            last_val_metrics = evaluate_loader(
                accelerator.unwrap_model(model), val_loader, args.variant, accelerator.device
            )
            logger.log_step(global_step, "val", last_val_metrics, epoch=t_cfg.epochs)
            if last_val_metrics.get("lm_loss", float("inf")) < best_val_loss:
                best_val_loss = last_val_metrics["lm_loss"]
                best_val_step = global_step
            summary = {
                "total_params": total_params,
                "final_step": global_step,
                "total_time_sec": round(time.time() - run_start_t, 2),
                "peak_gpu_mem_mb": round(
                    torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0, 2
                ),
                "best_val_lm_loss": best_val_loss,
                "best_val_step": best_val_step,
            }
            for k, v in last_val_metrics.items():
                summary[f"val_{k}"] = v
            summary_path = logger.save_summary(summary)
            print(f"[METRICS] Summary saved -> {summary_path}")


if __name__ == "__main__":
    main()
