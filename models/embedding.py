"""Dual from-scratch embedding layer with learned per-language tag vectors."""

import torch
import torch.nn as nn


class KannadaBertEmbedding(nn.Module):
    """Selects per-position embeddings from BERT or K1 tables using language tags."""

    def __init__(
        self,
        bert_vocab_size: int,
        k1_vocab_size: int,
        hidden_dim: int = 512,
        dtype: str = "float32",
        bert_init_std: float = 0.02,
        k1_init_std: float = 0.02,
        tag_init_std: float = 0.005,
    ):
        super().__init__()
        torch_dtype = getattr(torch, dtype)

        self.bert_embedding = nn.Embedding(bert_vocab_size, hidden_dim, dtype=torch_dtype)
        nn.init.normal_(self.bert_embedding.weight, mean=0.0, std=bert_init_std)

        self.k1_embedding = nn.Embedding(k1_vocab_size, hidden_dim, dtype=torch_dtype)
        nn.init.normal_(self.k1_embedding.weight, mean=0.0, std=k1_init_std)

        self.kannada_tag = nn.Parameter(torch.zeros(hidden_dim, dtype=torch_dtype))
        nn.init.normal_(self.kannada_tag, mean=0.0, std=tag_init_std)

        self.english_tag = nn.Parameter(torch.zeros(hidden_dim, dtype=torch_dtype))
        nn.init.normal_(self.english_tag, mean=0.0, std=tag_init_std)

        self.hidden_dim = hidden_dim
        self.dtype = torch_dtype

    def forward(self, ids: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(tags):
            tags = torch.tensor(tags, dtype=torch.long, device=ids.device)
        else:
            tags = tags.to(device=ids.device)

        k1_mask = tags if tags.dtype == torch.bool else (tags == 1)

        safe_ids_bert = torch.clamp(ids, max=self.bert_embedding.num_embeddings - 1)
        safe_ids_k1 = torch.clamp(ids, max=self.k1_embedding.num_embeddings - 1)

        bert_embeds = self.bert_embedding(safe_ids_bert) + self.english_tag
        k1_embeds = self.k1_embedding(safe_ids_k1) + self.kannada_tag

        mask_expanded = k1_mask.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        return torch.where(mask_expanded, k1_embeds, bert_embeds)
