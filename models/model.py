"""Top-level models: Language-Routed (KannadaBertModel) & Normal Baseline (BaselineBertModel)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import ModelConfig
from models.embedding import KannadaBertEmbedding
from models.output_head import KannadaBertOutputHead
from models.trunk import TransformerTrunk


class KannadaBertModel(nn.Module):
    """Language-routed model: dual embedding -> GPT-2 trunk -> dual output head + router."""

    def __init__(
        self,
        bert_vocab_size: int,
        k1_vocab_size: int,
        cfg: ModelConfig | None = None,
        eos_token_id: int = 28996,
    ):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        self.eos_token_id = eos_token_id
        self.hidden_dim = cfg.hidden_dim
        self.bert_vocab_size = bert_vocab_size
        self.k1_vocab_size = k1_vocab_size

        self.embedding = KannadaBertEmbedding(
            bert_vocab_size=bert_vocab_size,
            k1_vocab_size=k1_vocab_size,
            hidden_dim=cfg.hidden_dim,
            dtype=cfg.dtype,
            bert_init_std=cfg.bert_init_std,
            k1_init_std=cfg.k1_init_std,
            tag_init_std=cfg.tag_init_std,
        )
        self.trunk = TransformerTrunk(
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            d_model=cfg.hidden_dim,
            max_seq_len=cfg.max_seq_len,
            dropout=cfg.dropout,
        )
        self.output_head = KannadaBertOutputHead(
            bert_vocab_size=bert_vocab_size,
            k1_vocab_size=k1_vocab_size,
            hidden_dim=cfg.hidden_dim,
            dtype=cfg.dtype,
            bert_head_init_std=cfg.bert_init_std,
            k1_head_init_std=cfg.k1_init_std,
            router_init_std=cfg.router_init_std,
            router_loss_weight=cfg.router_loss_weight,
            confidence_threshold=cfg.confidence_threshold,
            detach_router=cfg.detach_router,
        )

    def forward(
        self,
        ids: torch.Tensor,
        tags: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        router_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        embeds = self.embedding(ids, tags)
        hidden_states = self.trunk(embeds, attention_mask=attention_mask)
        outputs = self.output_head(hidden_states)

        if labels is not None:
            r_labels = router_labels if router_labels is not None else tags
            outputs.update(self.output_head.compute_loss(outputs, labels, tags, r_labels))

        return outputs

    @torch.no_grad()
    def generate(
        self,
        ids: torch.Tensor,
        tags: torch.Tensor,
        max_new_tokens: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        max_new_tokens = max_new_tokens or self.cfg.max_new_tokens
        self.eval()
        cur_ids = ids.clone()
        cur_tags = tags.clone()

        for _ in range(max_new_tokens):
            cur_mask = attention_mask
            if cur_mask is not None:
                pad_len = cur_ids.shape[1] - cur_mask.shape[1]
                if pad_len > 0:
                    pad = torch.ones(
                        (cur_mask.shape[0], pad_len),
                        dtype=cur_mask.dtype,
                        device=cur_mask.device,
                    )
                    cur_mask = torch.cat([cur_mask, pad], dim=1)

            embeds = self.embedding(cur_ids, cur_tags)
            hidden_states = self.trunk(embeds, attention_mask=cur_mask)
            next_ids, next_tags, _ = self.output_head.predict_next_token(hidden_states[:, -1, :])

            cur_ids = torch.cat([cur_ids, next_ids.unsqueeze(1)], dim=1)
            cur_tags = torch.cat([cur_tags, next_tags.unsqueeze(1)], dim=1)
            if (next_ids == self.eos_token_id).all():
                break

        return cur_ids, cur_tags


class BaselineBertModel(nn.Module):
    """Normal unrouted baseline: single BERT embedding -> GPT-2 trunk -> single LM head."""

    def __init__(
        self,
        bert_vocab_size: int,
        cfg: ModelConfig | None = None,
        eos_token_id: int = 28996,
    ):
        super().__init__()
        cfg = cfg or ModelConfig(variant="baseline")
        self.cfg = cfg
        self.eos_token_id = eos_token_id
        self.hidden_dim = cfg.hidden_dim
        self.bert_vocab_size = bert_vocab_size
        torch_dtype = getattr(torch, cfg.dtype)

        self.embedding = nn.Embedding(bert_vocab_size, cfg.hidden_dim, dtype=torch_dtype)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=cfg.bert_init_std)

        self.trunk = TransformerTrunk(
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            d_model=cfg.hidden_dim,
            max_seq_len=cfg.max_seq_len,
            dropout=cfg.dropout,
        )

        self.output_head = nn.Linear(cfg.hidden_dim, bert_vocab_size, bias=False, dtype=torch_dtype)
        nn.init.normal_(self.output_head.weight, mean=0.0, std=cfg.bert_init_std)

    def forward(
        self,
        ids: torch.Tensor,
        tags: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        router_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        embeds = self.embedding(ids)
        hidden_states = self.trunk(embeds, attention_mask=attention_mask)
        logits = self.output_head(hidden_states)
        outputs = {"logits": logits}

        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.bert_vocab_size).float(),
                labels.view(-1),
                ignore_index=-100,
            )
            outputs["token_loss"] = loss
            outputs["total_loss"] = loss

        return outputs

    @torch.no_grad()
    def generate(
        self,
        ids: torch.Tensor,
        tags: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        max_new_tokens = max_new_tokens or self.cfg.max_new_tokens
        self.eval()
        cur_ids = ids.clone()

        for _ in range(max_new_tokens):
            cur_mask = attention_mask
            if cur_mask is not None:
                pad_len = cur_ids.shape[1] - cur_mask.shape[1]
                if pad_len > 0:
                    pad = torch.ones(
                        (cur_mask.shape[0], pad_len),
                        dtype=cur_mask.dtype,
                        device=cur_mask.device,
                    )
                    cur_mask = torch.cat([cur_mask, pad], dim=1)

            logits = self.forward(cur_ids, attention_mask=cur_mask)["logits"][:, -1, :]
            next_ids = logits.argmax(dim=-1)
            cur_ids = torch.cat([cur_ids, next_ids.unsqueeze(1)], dim=1)
            if (next_ids == self.eos_token_id).all():
                break

        cur_tags = torch.zeros_like(cur_ids)
        return cur_ids, cur_tags


def build_model(
    variant: str,
    bert_vocab_size: int,
    k1_vocab_size: int | None = None,
    cfg: ModelConfig | None = None,
    eos_token_id: int = 28996,
) -> nn.Module:
    """Factory returning either KannadaBertModel ('routed') or BaselineBertModel ('baseline')."""
    cfg = cfg or ModelConfig(variant=variant)
    if variant == "routed":
        if k1_vocab_size is None:
            raise ValueError("k1_vocab_size is required for variant='routed'")
        return KannadaBertModel(
            bert_vocab_size=bert_vocab_size,
            k1_vocab_size=k1_vocab_size,
            cfg=cfg,
            eos_token_id=eos_token_id,
        )
    if variant == "baseline":
        return BaselineBertModel(
            bert_vocab_size=bert_vocab_size,
            cfg=cfg,
            eos_token_id=eos_token_id,
        )
    raise ValueError(f"Unknown model variant: {variant!r}. Expected 'routed' or 'baseline'.")
