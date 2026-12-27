"""Decoder-only GPT-2 style Transformer trunk accepting external embeddings."""

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model


class TransformerTrunk(nn.Module):
    """Attention + FFN stack (from scratch) taking inputs_embeds directly."""

    def __init__(
        self,
        n_layer: int = 6,
        n_head: int = 8,
        d_model: int = 512,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        gpt2_config = GPT2Config(
            n_layer=n_layer,
            n_head=n_head,
            n_embd=d_model,
            n_positions=max_seq_len,
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
            vocab_size=1,  # dummy; wte is removed below
            bos_token_id=None,
            eos_token_id=None,
        )
        self.model = GPT2Model(gpt2_config)
        self.model.wte = None

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        return outputs.last_hidden_state
