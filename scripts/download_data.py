"""
Data Downloader (Internet: HuggingFace or Kaggle)
=================================================
Downloads raw training text into `data/raw/`:
  - Default (`--source hf`):
      * English: streams `HuggingFaceFW/fineweb` (same as 100mil-token.ipynb)
      * Kannada: streams `ai4bharat/sangraha` (`verified/kan`)
  - Kaggle (`--source kaggle`, requires `kagglehub`):
      * Downloads your exact Kaggle datasets (`lakshmeeshan/sangr-kann`,
        `lakshmeeshan/5000-plus`, `lakshmeeshan/kannada-corpus`) into `data/`.

Usage:
    python -m scripts.download_data
    python -m scripts.download_data --en-lines 400000 --kn-lines 200000
    python -m scripts.download_data --source kaggle
"""

import argparse
import glob
import os
import shutil

from datasets import load_dataset
from tqdm.auto import tqdm

from config.paths import PathConfig


def download_hf_text(
    dataset_name: str,
    out_path: str,
    num_lines: int,
    data_dir: str | None = None,
    split: str = "train",
    text_key: str = "text",
) -> None:
    """Stream a HuggingFace dataset from the internet and save `num_lines` lines."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"[HF] Streaming {dataset_name} (data_dir={data_dir}, split={split}) -> {out_path}")
    kwargs = {"split": split, "streaming": True}
    if data_dir:
        kwargs["data_dir"] = data_dir
    ds = load_dataset(dataset_name, **kwargs)

    written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in tqdm(ds, total=num_lines, desc=os.path.basename(out_path), unit="line"):
            line = (row.get(text_key) or "").replace("\n", " ").strip()
            if not line:
                continue
            f.write(line + "\n")
            written += 1
            if written >= num_lines:
                break
    print(f"[DONE] Wrote {written:,} lines -> {out_path}")


def download_from_kaggle() -> None:
    """Download the exact Kaggle datasets referenced in the notebooks."""
    import kagglehub

    targets = [
        ("lakshmeeshan/sangr-kann", "sangraha_kannada_clean.txt", "data/raw/sangraha_kannada_clean.txt"),
        ("lakshmeeshan/5000-plus", "mixed_fin.txt", "data/raw/mixed_fin.txt"),
        ("lakshmeeshan/kannada-corpus", "*.model", "data/tokenizer/kannada_k1_tokenizer.model"),
    ]
    for slug, pattern, dst in targets:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cache_dir = kagglehub.dataset_download(slug)
        matches = glob.glob(os.path.join(cache_dir, "**", pattern), recursive=True)
        if not matches:
            print(f"[WARN] Could not find {pattern} in {slug}")
            continue
        shutil.copy2(matches[0], dst)
        print(f"[KAGGLE] {slug} -> {dst}")


def main():
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Download English + Kannada data from the internet")
    parser.add_argument("--source", choices=["hf", "kaggle"], default="hf")
    parser.add_argument("--en-lines", type=int, default=400_000)
    parser.add_argument("--kn-lines", type=int, default=200_000)
    args = parser.parse_args()

    if args.source == "kaggle":
        download_from_kaggle()
        return

    download_hf_text(
        paths.hf_english_dataset,
        "data/raw/fineweb_english.txt",
        num_lines=args.en_lines,
        split=paths.hf_english_split,
    )
    download_hf_text(
        "ai4bharat/sangraha",
        paths.sangraha_path,
        num_lines=args.kn_lines,
        data_dir="verified/kan",
        split="train",
    )


if __name__ == "__main__":
    main()
