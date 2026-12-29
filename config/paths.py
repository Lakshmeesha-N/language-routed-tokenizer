"""Centralized filesystem and HuggingFace paths (env-overridable)."""

import os
from dataclasses import dataclass


@dataclass
class PathConfig:
    # Base English tokenizer (for routed) & unified baseline tokenizer (Sarvam)
    bert_model_name: str = os.getenv("BERT_MODEL_NAME", "bert-base-cased")
    baseline_model_name: str = os.getenv("BASELINE_MODEL_NAME", "sarvamai/sarvam-1")

    # Custom Kannada SentencePiece model (K1)
    k1_model_path: str = os.getenv(
        "K1_MODEL_PATH",
        "tokenizer/kannada_k1_tokenizer.model",
    )

    # Raw corpus paths (for K1 training & offline pre-tokenization)
    sangraha_path: str = os.getenv(
        "SANGRAHA_PATH",
        "data/raw/sangraha_kannada_clean.txt",
    )
    wiki_path: str = os.getenv(
        "WIKI_PATH",
        "data/raw/wikipedia_kannada_clean.txt",
    )
    hf_english_dataset: str = os.getenv("HF_ENGLISH_DATASET", "HuggingFaceFW/fineweb")
    hf_english_split: str = os.getenv("HF_ENGLISH_SPLIT", "train")

    # Tokenized data & outputs
    tokenizer_output_dir: str = os.getenv("TOKENIZER_OUTPUT_DIR", "tokenizer")
    tokenized_dir: str = os.getenv("TOKENIZED_DIR", "data/tokenized")
    tokenized_file: str = os.getenv("TOKENIZED_FILE", "data/tokenized/tokenized_output.pt")

    # Checkpoints & logs
    checkpoint_dir: str = os.getenv("CHECKPOINT_DIR", "checkpoints")
    log_dir: str = os.getenv("LOG_DIR", "logs")
    resume_from: str | None = os.getenv("RESUME_FROM", None)
