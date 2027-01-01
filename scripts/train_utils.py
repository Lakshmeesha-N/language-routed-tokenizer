"""Training helpers: loss computation, previews, checkpointing, and DDP utilities."""

import os
import torch
import torch.distributed as dist
import torch.nn.functional as F


def ranks_agree_skip(accelerator, local_skip: bool) -> bool:
    if not accelerator.use_distributed:
        return bool(local_skip)
    try:
        t = torch.tensor([1 if local_skip else 0], device=accelerator.device, dtype=torch.int32)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(int(t.item()) > 0)
    except Exception as e:
        if accelerator.is_main_process:
            print(f"[WARN] all_reduce failed: {e}")
        return True


def safe_barrier(accelerator, tag: str = "barrier") -> None:
    if not accelerator.use_distributed:
        return
    try:
        accelerator.wait_for_everyone()
    except Exception as e:
        if accelerator.is_main_process:
            print(f"[WARN] wait_for_everyone({tag}) failed: {e}")


def compute_loss_for_variant(
    variant: str,
    output: dict[str, torch.Tensor],
    target_ids: torch.Tensor,
    target_tags: torch.Tensor,
    router_loss_weight: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_loss, lm_loss, router_loss) for either 'routed' or 'baseline'."""
    if variant == "baseline":
        logits = output["logits"]
        lm_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(),
            target_ids.view(-1),
            ignore_index=-100,
        )
        zero = torch.zeros((), device=logits.device, dtype=torch.float32)
        return lm_loss, lm_loss, zero

    bert_logits = output["bert_logits"]
    k1_logits = output["k1_logits"]
    router_logits = output["router_logits"]

    valid = target_ids != -100
    is_k1 = target_tags == 1

    terms = []
    total_tokens = 0

    for mask, logits in ((valid & (~is_k1), bert_logits), (valid & is_k1, k1_logits)):
        if mask.any():
            n = int(mask.sum().item())
            ce = F.cross_entropy(logits[mask].float(), target_ids[mask])
            terms.append(ce * float(n))
            total_tokens += n

    if not terms or total_tokens == 0:
        lm_loss = torch.zeros((), device=target_ids.device, requires_grad=True)
    else:
        lm_loss = torch.stack(terms).sum() / float(total_tokens)

    dummy = (bert_logits.sum() + k1_logits.sum()) * 0.0
    lm_loss = lm_loss + dummy

    router_loss = F.cross_entropy(
        router_logits.reshape(-1, 2).float(),
        target_tags.reshape(-1),
        ignore_index=-100,
    )
    total_loss = lm_loss + router_loss_weight * router_loss
    return total_loss, lm_loss, router_loss


def print_preview(model, tok, prompts: list[str], device, variant: str = "routed", topk: int = 3) -> None:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for prompt in prompts:
                ids, tags = tok.encode(prompt, return_tags=True)
                ids_t = torch.tensor([ids], device=device)
                tags_t = torch.tensor([tags], device=device)
                output = model(ids_t, tags_t)

                if variant == "baseline":
                    logits = output["logits"][0, -1]
                    probs = torch.softmax(logits.float(), dim=-1)
                    top_probs, top_ids = probs.topk(topk)
                    cands = [f"'{tok.decode([tid])}' ({p:.2%})" for tid, p in zip(top_ids.tolist(), top_probs.tolist())]
                    print(f"  [{prompt}] -> BASELINE | top-{topk}: {', '.join(cands)}")
                else:
                    use_k1 = output["router_logits"][0, -1].argmax().item() == 1
                    logits = output["k1_logits"][0, -1] if use_k1 else output["bert_logits"][0, -1]
                    probs = torch.softmax(logits.float(), dim=-1)
                    top_probs, top_ids = probs.topk(topk)
                    cands = [
                        f"'{tok.decode([tid], [1 if use_k1 else 0])}' ({p:.2%})"
                        for tid, p in zip(top_ids.tolist(), top_probs.tolist())
                    ]
                    print(f"  [{prompt}] -> router={'K1' if use_k1 else 'BERT'} | top-{topk}: {', '.join(cands)}")
    finally:
        if was_training:
            model.train()


def _list_checkpoints(ckpt_dir: str) -> list[tuple[int, str]]:
    if not os.path.isdir(ckpt_dir):
        return []
    items = []
    for fn in os.listdir(ckpt_dir):
        if fn.startswith("step") and fn.endswith(".pt"):
            try:
                items.append((int(fn[4:-3]), os.path.join(ckpt_dir, fn)))
            except ValueError:
                continue
    items.sort(key=lambda x: x[0])
    return items


def _prune_old_checkpoints(ckpt_dir: str, keep_last_n: int = 1) -> None:
    items = _list_checkpoints(ckpt_dir)
    if len(items) <= keep_last_n:
        return
    for _, path in items[:-keep_last_n]:
        try:
            os.remove(path)
            print(f"[CKPT] Pruned old checkpoint: {os.path.basename(path)}")
        except Exception as e:
            print(f"[CKPT][WARN] Could not delete {path}: {e}")


def save_checkpoint(
    accelerator,
    model,
    optimizer,
    scheduler,
    step: int,
    tfile: str,
    path: str,
    variant: str = "routed",
    keep_last_n: int = 1,
) -> bool:
    if not accelerator.is_main_process:
        return True
    try:
        unwrapped = accelerator.unwrap_model(model)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "variant": variant,
                "embedding": unwrapped.embedding.state_dict(),
                "trunk": unwrapped.trunk.state_dict(),
                "output_head": unwrapped.output_head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "global_step": step,
                "last_tokenized_file": tfile,
            },
            path,
        )
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[CKPT] Saved -> {path} (step={step}, {size_mb:.1f} MB)")
        _prune_old_checkpoints(os.path.dirname(path), keep_last_n=keep_last_n)
        return True
    except Exception as e:
        print(f"[CKPT][ERROR] Save failed at {path}: {type(e).__name__}: {e}")
        return False


def resolve_checkpoint_path(path: str | None) -> str | None:
    """Resolve a checkpoint file or directory (picks latest step*.pt) to a .pt path."""
    if not path or not os.path.exists(path):
        return None
    if os.path.isdir(path):
        items = _list_checkpoints(path)
        return items[-1][1] if items else None
    return path


def load_checkpoint(
    accelerator,
    model,
    optimizer,
    scheduler,
    path: str | None,
    device,
    restore_optimizer: bool = False,
    restore_scheduler: bool = False,
) -> int:
    path = resolve_checkpoint_path(path)
    if path is None or not os.path.exists(path):
        if accelerator.is_main_process:
            print("[CKPT] No checkpoint — starting fresh.")
        return 0
    try:
        unwrapped = accelerator.unwrap_model(model)
        ckpt = torch.load(path, map_location=device)
        unwrapped.embedding.load_state_dict(ckpt["embedding"])
        unwrapped.trunk.load_state_dict(ckpt["trunk"])
        unwrapped.output_head.load_state_dict(ckpt["output_head"])
        if accelerator.is_main_process:
            print("[CKPT] Model weights LOADED (embedding, trunk, output_head).")

        if restore_optimizer and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if restore_scheduler and "scheduler" in ckpt and scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler"])

        step = ckpt.get("global_step", 0)
        if accelerator.is_main_process:
            print(f"[CKPT] Resumed from {path} -> step={step}")
        return step
    except Exception as e:
        if accelerator.is_main_process:
            print(f"[CKPT][ERROR] Load failed from {path}: {type(e).__name__}: {e}")
        return 0
