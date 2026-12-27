"""Model hyperparameters for both Baseline and Language-Routed variants."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    # "routed" = dual-vocab (BERT + K1) with language tags & router head
    # "baseline" = standard single-vocab (BERT only) GPT-2 trunk + single LM head
    variant: str = "routed"

    # Shared TransformerTrunk dimensions
    hidden_dim: int = 512
    n_layer: int = 6
    n_head: int = 8
    max_seq_len: int = 512
    dropout: float = 0.1
    dtype: str = "float32"

    # Initialization stds
    bert_init_std: float = 0.02
    k1_init_std: float = 0.02
    tag_init_std: float = 0.005
    router_init_std: float = 0.02

    # Router & generation settings (routed variant)
    router_loss_weight: float = 0.3
    confidence_threshold: float = 0.8
    detach_router: bool = True
    max_new_tokens: int = 128
