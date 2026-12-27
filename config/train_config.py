"""Training hyperparameters and runtime options."""

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    run_name: str = "routed_bert_k1"
    epochs: int = 2
    target_tokens: int = 2048
    max_seq_len: int = 512
    learning_rate: float = 1e-5
    weight_decay: float = 0.1
    warmup_ratio: float = 0.05
    warmup_steps: int = 200
    grad_accum_steps: int = 8
    max_grad_norm: float = 1.0

    val_split: float = 0.05
    seed: int = 42

    log_every: int = 10
    eval_every: int = 100
    save_every: int = 500
    keep_last_n_ckpts: int = 1
    preview_every_steps: int = 500

    use_torch_compile: bool = False
    num_workers: int = 2
    restore_optimizer: bool = False
    restore_scheduler: bool = False

    preview_topk: int = 3
    preview_prompts: list[str] = field(
        default_factory=lambda: [
            "ನಾನು schoole ಇಂದ ",
            "ಬೆಂಗಳೂರು ಒಂದು",
            "capital city of banglore ",
        ]
    )
