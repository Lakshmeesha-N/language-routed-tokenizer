"""Dataset, token-budget batch sampler, collator, and train/val split helpers."""

import random
import torch
from torch.utils.data import Dataset, Sampler

from models.tokenizer import KANNADA_RANGE, TAG_BERT, TAG_K1


def normalize_examples(
    examples: list,
    max_seq_len: int = 512,
    variant: str = "routed",
    routed_tok=None,
    baseline_tok=None,
) -> list[dict]:
    """
    Normalize loaded .pt examples into [{"input_ids", "input_tags", "length"}].

    For variant="baseline", examples pre-tokenized with `routed_tok` are decoded
    and re-encoded using `baseline_tok` (e.g. Sarvam) so both models train on
    the exact same underlying text.
    """
    ids_keys = ("input_ids", "ids", "tokens", "token_ids")
    tags_keys = ("input_tags", "tags", "tag_ids")

    norm = []
    skipped_long = 0
    for ex in examples:
        ids = None
        for k in ids_keys:
            if isinstance(ex, dict) and k in ex:
                ids = ex[k]
                break
        if ids is None:
            if isinstance(ex, (list, tuple)) and len(ex) >= 2:
                ids, tags = ex[0], ex[1]
            else:
                raise KeyError(f"Cannot find ids in {type(ex)}")
        else:
            tags = None
            for k in tags_keys:
                if k in ex:
                    tags = ex[k]
                    break

        if tags is None:
            tags = [TAG_BERT] * len(ids)

        if torch.is_tensor(ids):
            ids = ids.tolist()
        if torch.is_tensor(tags):
            tags = tags.tolist()

        if variant == "baseline":
            if routed_tok is None or baseline_tok is None:
                raise ValueError("routed_tok and baseline_tok are required to convert examples for baseline")
            text = routed_tok.decode(ids, tags)
            enc = baseline_tok.bert_tok(
                text, add_special_tokens=False, return_offsets_mapping=True
            )
            ids = enc["input_ids"]
            tags = []
            en_bytes = 0
            kn_bytes = 0
            for s, e in enc["offset_mapping"]:
                piece_bytes = len(text[s:e].encode("utf-8"))
                if KANNADA_RANGE.search(text[s:e]):
                    tags.append(TAG_K1)
                    kn_bytes += piece_bytes
                else:
                    tags.append(TAG_BERT)
                    en_bytes += piece_bytes
            if not ids:
                continue
        else:
            en_bytes = 0
            kn_bytes = 0
            if routed_tok is not None:
                if not hasattr(routed_tok, "_bpb_cache"):
                    bert_cache: dict[int, int] = {}
                    k1_cache: dict[int, int] = {}
                    routed_tok._bpb_cache = (bert_cache, k1_cache)
                else:
                    bert_cache, k1_cache = routed_tok._bpb_cache
                for tid, tg in zip(ids, tags):
                    tid_i = int(tid)
                    if int(tg) == TAG_K1:
                        b = k1_cache.get(tid_i)
                        if b is None:
                            p = "" if (routed_tok.k1_tok.is_control(tid_i) or routed_tok.k1_tok.is_unknown(tid_i)) else routed_tok.k1_tok.id_to_piece(tid_i).replace("▁", " ")
                            b = len(p.encode("utf-8"))
                            k1_cache[tid_i] = b
                        kn_bytes += b
                    else:
                        b = bert_cache.get(tid_i)
                        if b is None:
                            p = routed_tok.bert_tok.decode([tid_i], skip_special_tokens=True)
                            b = len(p.encode("utf-8"))
                            bert_cache[tid_i] = b
                        en_bytes += b

        if len(ids) > max_seq_len:
            skipped_long += 1
            continue

        norm.append(
            {
                "input_ids": [int(t) for t in ids],
                "input_tags": [int(t) for t in tags],
                "length": len(ids),
                "en_bytes": en_bytes,
                "kn_bytes": kn_bytes,
                "n_bytes": en_bytes + kn_bytes,
            }
        )

    print(f"[NORM] ({variant}) Normalized {len(norm)} examples, skipped {skipped_long} > {max_seq_len}")
    return norm


def split_train_val(examples: list[dict], val_split: float = 0.05, seed: int = 42):
    """Deterministic train/val split for fair baseline vs. routed comparison."""
    if val_split <= 0.0 or len(examples) < 20:
        return examples, []
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    n_val = max(1, int(len(examples) * val_split))
    val_idx = set(indices[:n_val])
    train_ex = [examples[i] for i in range(len(examples)) if i not in val_idx]
    val_ex = [examples[i] for i in range(len(examples)) if i in val_idx]
    return train_ex, val_ex


class PreTokenizedDataset(Dataset):
    def __init__(self, examples: list[dict]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


class TokenBudgetBatchSampler(Sampler):
    """Groups similar-length sequences up to `target_tokens` per batch."""

    def __init__(
        self,
        lengths: list[int],
        target_tokens: int = 512,
        shuffle: bool = True,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
    ):
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.target_tokens = target_tokens
        self.lengths = lengths

        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        if shuffle:
            g = torch.Generator().manual_seed(seed)
            chunk = 64
            for start in range(0, len(order), chunk):
                block = order[start : start + chunk]
                perm = torch.randperm(len(block), generator=g).tolist()
                order[start : start + chunk] = [block[p] for p in perm]

        batches, batch, batch_max_len = [], [], 0
        for idx in order:
            length = max(1, lengths[idx])
            new_max = max(batch_max_len, length)
            if batch and (len(batch) + 1) * new_max > self.target_tokens:
                batches.append(batch)
                batch = [idx]
                batch_max_len = length
            else:
                batch.append(idx)
                batch_max_len = new_max
        if batch:
            batches.append(batch)

        n = len(batches)
        total = ((n + self.num_replicas - 1) // self.num_replicas) * self.num_replicas
        if total > n:
            batches = batches + [batches[-1]] * (total - n)

        self.batches = batches
        self.total = total

    def __iter__(self):
        for i in range(self.rank, self.total, self.num_replicas):
            yield self.batches[i]

    def __len__(self) -> int:
        return self.total // self.num_replicas


def make_collate_fn(eos_id: int, pad_id: int):
    """Shifts sequences for next-token prediction and pads to batch max length."""

    def collate(batch):
        processed = []
        for item in batch:
            ids, tags = item["input_ids"], item["input_tags"]
            ids_full = list(ids) + [eos_id]
            tags_full = list(tags) + [TAG_BERT]
            processed.append(
                {
                    "input_ids": ids_full[:-1],
                    "target_ids": ids_full[1:],
                    "input_tags": tags_full[:-1],
                    "target_tags": tags_full[1:],
                    "length": len(ids_full) - 1,
                }
            )

        max_len = max(p["length"] for p in processed)
        bsz = len(processed)
        input_ids_t = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        target_ids_t = torch.full((bsz, max_len), -100, dtype=torch.long)
        input_tags_t = torch.full((bsz, max_len), TAG_BERT, dtype=torch.long)
        target_tags_t = torch.full((bsz, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

        for i, p in enumerate(processed):
            seq_len = p["length"]
            input_ids_t[i, :seq_len] = torch.tensor(p["input_ids"], dtype=torch.long)
            target_ids_t[i, :seq_len] = torch.tensor(p["target_ids"], dtype=torch.long)
            input_tags_t[i, :seq_len] = torch.tensor(p["input_tags"], dtype=torch.long)
            target_tags_t[i, :seq_len] = torch.tensor(p["target_tags"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1

        return {
            "input_ids": input_ids_t,
            "target_ids": target_ids_t,
            "input_tags": input_tags_t,
            "target_tags": target_tags_t,
            "attention_mask": attention_mask,
            "en_bytes": float(sum(item.get("en_bytes", 0) for item in batch)),
            "kn_bytes": float(sum(item.get("kn_bytes", 0) for item in batch)),
            "n_bytes": float(sum(item.get("n_bytes", 0) for item in batch)),
        }

    return collate
