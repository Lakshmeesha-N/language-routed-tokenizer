"""Per-language output heads (BERT + K1) and token-level language router."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KannadaBertOutputHead(nn.Module):
    """Dual LM heads with a linear router and confidence-gated inference merge."""

    def __init__(
        self,
        bert_vocab_size: int,
        k1_vocab_size: int,
        hidden_dim: int = 512,
        dtype: str = "float32",
        bert_head_init_std: float = 0.02,
        k1_head_init_std: float = 0.02,
        router_init_std: float = 0.02,
        router_loss_weight: float = 0.3,
        confidence_threshold: float = 0.8,
        detach_router: bool = True,
    ):
        super().__init__()
        torch_dtype = getattr(torch, dtype)

        self.bert_head = nn.Linear(hidden_dim, bert_vocab_size, bias=False, dtype=torch_dtype)
        nn.init.normal_(self.bert_head.weight, mean=0.0, std=bert_head_init_std)

        self.k1_head = nn.Linear(hidden_dim, k1_vocab_size, bias=False, dtype=torch_dtype)
        nn.init.normal_(self.k1_head.weight, mean=0.0, std=k1_head_init_std)

        self.router = nn.Linear(hidden_dim, 2, dtype=torch_dtype)
        nn.init.normal_(self.router.weight, mean=0.0, std=router_init_std)
        nn.init.zeros_(self.router.bias)

        self.hidden_dim = hidden_dim
        self.dtype = torch_dtype
        self.bert_vocab_size = bert_vocab_size
        self.k1_vocab_size = k1_vocab_size
        self.router_loss_weight = router_loss_weight
        self.confidence_threshold = confidence_threshold
        self.detach_router = detach_router

    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        router_input = hidden_states.detach() if self.detach_router else hidden_states
        return {
            "bert_logits": self.bert_head(hidden_states),
            "k1_logits": self.k1_head(hidden_states),
            "router_logits": self.router(router_input),
        }

    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
        tags: torch.Tensor,
        router_labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bert_logits = outputs["bert_logits"]
        k1_logits = outputs["k1_logits"]
        router_logits = outputs["router_logits"]

        valid = labels != -100
        is_k1 = tags == 1

        terms = []
        total_tokens = 0

        bert_mask = valid & (~is_k1)
        if bert_mask.any():
            n = int(bert_mask.sum().item())
            ce = F.cross_entropy(bert_logits[bert_mask].float(), labels[bert_mask])
            terms.append(ce * float(n))
            total_tokens += n

        k1_mask = valid & is_k1
        if k1_mask.any():
            n = int(k1_mask.sum().item())
            ce = F.cross_entropy(k1_logits[k1_mask].float(), labels[k1_mask])
            terms.append(ce * float(n))
            total_tokens += n

        if not terms or total_tokens == 0:
            token_loss = torch.zeros((), device=labels.device, dtype=torch.float32, requires_grad=True)
        else:
            token_loss = torch.stack(terms).sum() / float(total_tokens)

        router_loss = F.cross_entropy(
            router_logits.view(-1, 2).float(),
            router_labels.view(-1),
            ignore_index=-100,
        )

        total_loss = token_loss + self.router_loss_weight * router_loss
        return {
            "total_loss": total_loss,
            "token_loss": token_loss,
            "router_loss": router_loss,
        }

    @torch.no_grad()
    def predict_next_token(self, hidden_state_last: torch.Tensor):
        """Confidence-gated merge: hard-route when confident, else merge both heads."""
        router_probs = F.softmax(self.router(hidden_state_last).float(), dim=-1)
        top_prob, top_lang = router_probs.max(dim=-1)

        bert_logits = self.bert_head(hidden_state_last).float()
        k1_logits = self.k1_head(hidden_state_last).float()

        batch_size = hidden_state_last.shape[0]
        predicted_ids = torch.zeros(batch_size, dtype=torch.long, device=hidden_state_last.device)
        predicted_tags = torch.zeros(batch_size, dtype=torch.long, device=hidden_state_last.device)
        confident = top_prob >= self.confidence_threshold

        for i in range(batch_size):
            if confident[i]:
                if top_lang[i] == 0:
                    predicted_ids[i] = bert_logits[i].argmax()
                    predicted_tags[i] = 0
                else:
                    predicted_ids[i] = k1_logits[i].argmax()
                    predicted_tags[i] = 1
            else:
                combined_logits = torch.cat([bert_logits[i], k1_logits[i]], dim=-1)
                best_id = combined_logits.argmax()
                if best_id < self.bert_vocab_size:
                    predicted_ids[i] = best_id
                    predicted_tags[i] = 0
                else:
                    predicted_ids[i] = best_id - self.bert_vocab_size
                    predicted_tags[i] = 1

        return predicted_ids, predicted_tags, top_prob
