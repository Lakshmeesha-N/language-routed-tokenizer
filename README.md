# Language-Routed Dual-Vocabulary Language Modeling for Kannada–English

**An empirical study comparing a language-routed dual-vocabulary decoder-only Transformer (`bert-base-cased` + custom Kannada SentencePiece `K1`) against a unified Indic-aware baseline (`sarvamai/sarvam-1`), alongside a cross-tokenizer fertility benchmark.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1.0-ee4c2c)
![Transformers](https://img.shields.io/badge/Transformers-%E2%89%A54.40.0-ffd21e)
![Accelerate](https://img.shields.io/badge/Accelerate-%E2%89%A50.30.0-blue)
![License](https://img.shields.io/badge/License-TODO-lightgrey)

---

## Table of Contents

- [Abstract](#abstract)
- [Motivation and Background](#motivation-and-background)
- [Research Question and Hypotheses](#research-question-and-hypotheses)
- [Methodology](#methodology)
  - [System Architecture](#system-architecture)
  - [Data Pipeline](#data-pipeline)
  - [Mathematical Formulation](#mathematical-formulation)
  - [Hyperparameters and Training Environment](#hyperparameters-and-training-environment)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
  - [Tokenizer Fertility Benchmark](#tokenizer-fertility-benchmark)
  - [Language Modeling Validation Summary](#language-modeling-validation-summary)
  - [Side-by-Side Comparison Figures](#side-by-side-comparison-figures)
  - [Baseline (`sarvamai/sarvam-1`) Individual Analysis](#baseline-sarvamaisarvam-1-individual-analysis)
  - [Routed (`bert-base-cased` + `K1`) Individual Analysis](#routed-bert-base-cased--k1-individual-analysis)
- [Analysis and Discussion](#analysis-and-discussion)
- [Reproducibility](#reproducibility)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
- [Future Work](#future-work)
- [Citation](#citation)
- [License and Acknowledgements](#license-and-acknowledgements)

---

## Abstract

Subword tokenizers trained primarily on Latin-script corpora suffer from severe vocabulary fragmentation or `[UNK]` collapse on Dravidian scripts such as Kannada (`U+0C80–U+0CFF`), whereas unified multilingual tokenizers inflate embedding and output-projection parameter counts and over-segment agglutinative Kannada morphology. We investigate **language-routed dual-vocabulary language modeling**: partitioning text by Unicode script so English/Latin tokens are handled by `bert-base-cased` ($|V_0| = 28{,}997$, $\text{tag}=0$) and Kannada tokens by our dedicated SentencePiece Unigram tokenizer `K1` stored in `tokenizer/kannada_k1_tokenizer.model` ($|V_1| = 24{,}000$, $\text{tag}=1$), sharing a 6-layer, 512-dimensional GPT-2 decoder trunk with language-specific embeddings, dual LM heads, and a detached linear router. In intrinsic tokenization benchmarks, `K1` achieves **19.1%–39.2% lower Kannada fertility** ($1.460$ vs. $2.400$ tokens/word on standard words) than `sarvamai/sarvam-1`'s tokenizer. Under identical trunk capacity and 2-epoch DDP training against a **from-scratch baseline using `sarvamai/sarvam-1`'s tokenizer** ($88.91\text{M}$ params), the routed model ($73.45\text{M}$ params) has 17.4% fewer parameters and 21.6% lower peak VRAM ($1{,}948.38\text{ MB}$ vs. $2{,}485.95\text{ MB}$) due to its smaller combined vocabulary ($52{,}997$ vs. $68{,}096$), reaches **94.12%** router accuracy, and exhibits higher raw per-token Kannada PPL (**1,154.26** vs. **153.67**) due to coarser `K1` token granularity and fewer gradient updates per language head (note that raw per-token PPL and accuracy are not directly comparable across differing tokenizers without bits-per-byte normalization).

---

## Motivation and Background

Multilingual autoregressive language models face a fundamental tokenization trade-off:

1. **Latin-centric tokenizers (`bert-base-cased`):** Lack Kannada Unicode coverage and collapse Kannada words into `[UNK]` tokens, producing degenerate low-loss `[UNK] -> [UNK]` predictions while failing to represent Kannada text.
2. **Byte-level multilingual tokenizers (e.g., Qwen):** Eliminate `[UNK]` collapse via UTF-8 byte fallback, but require very large vocabularies ($\sim 151\text{k}$ tokens) and split Kannada into long byte-level sequences, increasing context consumption and attention cost.
3. **Indic-aware unified tokenizers (`sarvamai/sarvam-1`):** Provide native Kannada script coverage without `[UNK]` collapse, but share a single large embedding/output table ($68{,}096$ tokens) across all scripts and still over-segment Kannada words ($2.400$ tokens/word).

This project tests whether **language-routed modularization**—pairing a compact, high-compression Kannada tokenizer (`tokenizer/kannada_k1_tokenizer.model`) with an English tokenizer over a shared Transformer trunk—can improve token efficiency, reduce parameter count and VRAM, and maintain competitive bilingual modeling. **Note on scope:** Due to GPU compute constraints, this study is restricted to two languages (Kannada and English); extending the same routing mechanism to additional Indic scripts is left for future work.

---

## Research Question and Hypotheses

**Research Question:** *Can a language-routed dual-vocabulary Transformer (`bert-base-cased` + `K1`, $73.45\text{M}$ params) match or outperform a unified Indic-aware baseline (`sarvamai/sarvam-1`, $88.91\text{M}$ params) in token efficiency, memory footprint, and bilingual next-token prediction under identical trunk architecture and training constraints?*

- **Hypothesis $H_1$ (Tokenization Fertility):** A dedicated 24k SentencePiece Unigram Kannada tokenizer (`K1`) achieves substantially lower fertility (fewer tokens per word/sentence) on Kannada text than a unified multilingual tokenizer (`sarvamai/sarvam-1`). *(Supported: 25.0%–39.2% reduction.)*
- **Hypothesis $H_2$ (Smaller-Vocab Parameter & Memory Footprint):** Using a smaller combined vocabulary ($28{,}997 + 24{,}000 = 52{,}997$ vs. $68{,}096$) reduces total embedding/head parameters and peak GPU memory, while routing caps each per-step softmax at $\le 28{,}997$ logits. *(Observed: −17.39% parameters, −21.62% peak VRAM from the smaller total vocab; matched-vocab single-tokenizer ablation is `TODO`.)*
- **Hypothesis $H_3$ (Routing Learnability):** A linear classifier on detached trunk hidden states predicts the next token's script ($\text{EN}$ vs. $\text{KN}$) with $>90\%$ accuracy. *(Supported: 94.12% validation router accuracy.)*
- **Hypothesis $H_4$ (Bilingual LM Parity):** Dual specialization matches or improves bilingual modeling over a unified-tokenizer baseline in 2 epochs. *(Inconclusive / not yet supported: raw token PPL and accuracy are not directly comparable across differing tokenizers, and `K1` head updates are halved.)*

---

## Methodology

### System Architecture

Both variants share an identical 6-layer, 8-head, 512-dimensional decoder-only `TransformerTrunk` (`GPT2Model` with `wte=None`, `max_seq_len=512`, `dropout=0.1`) and differ only in tokenization, input embedding, and output projection:

```text
                       Input Text (English + Kannada)
                                     │
         ┌───────────────────────────┴───────────────────────────┐
         ▼                                                       ▼
  [Baseline Variant]                                     [Routed Variant]
  sarvamai/sarvam-1                               Unicode Script Split (U+0C80–U+0CFF)
  (|V| = 68,096)                                    ├── English/Other → bert-base-cased (tag=0, |V₀|=28,997)
         │                                          └── Kannada       → K1 SentencePiece (tag=1, |V₁|=24,000)
         ▼                                                       │
  nn.Embedding(68096, 512)                                       ▼
         │                                        Dual Embedding + Learned Language Tag Vectors
         │                                        (bert_embedding + τ_EN) or (k1_embedding + τ_KN)
         └───────────────────────────┬───────────────────────────┘
                                     ▼
                  Shared 6-Layer, 8-Head, d=512 GPT-2 Trunk
                                     │
         ┌───────────────────────────┴───────────────────────────┐
         ▼                                                       ▼
  [Baseline Output Head]                                [Routed Output Head]
  Linear(512 → 68096)                             ├── bert_head: Linear(512 → 28,997)
                                                  ├── k1_head:   Linear(512 → 24,000)
                                                  └── router:    Linear(512 → 2) on detached h
```

#### How Language-Routed Tokenization & Tagging Works (Example)

Unlike a standard single-vocabulary tokenizer, `KannadaBertTokenizer` (`models/tokenizer.py`) both **tokenizes** and **assigns a per-token language label (`tag`)** to every token. Both vocabularies keep their own 0-based ID ranges, and the `tag` tells the embedding layer, dual LM heads, and router which vocabulary each token belongs to:

```text
Input text: "I am learning Kannada ಮತ್ತು ಅಭ್ಯಾಸ"

1. Script segmentation (regex U+0C80–U+0CFF):
   ├── Chunk 1 ("other"):   "I am learning Kannada"  → routed to bert-base-cased (tag = 0)
   └── Chunk 2 ("kannada"): " ಮತ್ತು ಅಭ್ಯಾಸ"          → routed to K1 SentencePiece (tag = 1)

2. Emitted parallel sequences (ids, tags):
   Tokens:  ['I', 'am', 'learning', 'Kannada', '▁ಮತ್ತು', '▁ಅಭ್ಯಾಸ']
   ids:     [146, 1821, 3776,       ...,       1842,    9104]      # 0-based within each vocab
   tags:    [  0,    0,    0,       0,            1,       1]      # 0 = English/BERT, 1 = Kannada/K1
```

During `forward(ids, tags)`, positions with `tag=0` look up `bert_embedding + τ_EN` and supervise `bert_head`, while positions with `tag=1` look up `k1_embedding + τ_KN` and supervise `k1_head`, and the router learns to predict the next token's `tag` (`0` vs. `1`). *(The experimental v2 extension in `models/next_v2_tokenizer.py` uses the exact same `tag=0` / `tag=1` mechanism for `Qwen + K1`.)*

### Data Pipeline

1. **Corpora (`scripts/download_data.py`):**
   - **English:** `HuggingFaceFW/fineweb` (`split="train"`), streamed via Hugging Face `datasets`.
   - **Kannada:** `ai4bharat/sangraha` (`data_dir="verified/kan"`, `split="train"`).
2. **Pre-tokenization (`scripts/pretokenize.py`):**
   - `--mode balanced` tokenizes Kannada and English lines with `KannadaBertTokenizer`, discards empty sequences and sequences $>512$ tokens, truncates both languages to $n = \min(|\text{KN}|, |\text{EN}|)$ for exact 50/50 example balance, and shuffles with `seed=42`.
3. **Identical-Text Baseline Conversion (`scripts/data_utils.py`):**
   - `normalize_examples(..., variant="baseline")` decodes the exact pre-tokenized `.pt` examples via `KannadaBertTokenizer.decode()` and re-encodes them with `sarvamai/sarvam-1` (`return_offsets_mapping=True`), assigning per-token script tags (`TAG_K1=1` where `[\u0C80-\u0CFF]+` matches, else `TAG_BERT=0`) for apples-to-apples per-language evaluation.
4. **Train/Validation Split:** Deterministic 95% train / 5% validation split (`val_split=0.05`, `seed=42`).

### Mathematical Formulation

For the **routed** model (`KannadaBertModel`), given token ID $x_t$ and script tag $s_t \in \{0, 1\}$ at position $t$:

$$e_t = \begin{cases} E_{\text{BERT}}(x_t) + \tau_{\text{EN}}, & s_t = 0 \\ E_{\text{K1}}(x_t) + \tau_{\text{KN}}, & s_t = 1 \end{cases}$$

where $\tau_{\text{EN}}, \tau_{\text{KN}} \in \mathbb{R}^{512}$ are learned language tag vectors (`tag_init_std=0.005`). Trunk hidden states $h_t = \text{Trunk}(e_{\le t})$ feed dual LM heads and a detached linear router (`detach_router=True`):

$$z_t^{\text{EN}} = W_{\text{BERT}} h_t, \quad z_t^{\text{KN}} = W_{\text{K1}} h_t, \quad r_t = W_{\text{router}}\,\text{sg}(h_t) + b_{\text{router}}$$

Training minimizes the token-weighted cross-entropy plus weighted router cross-entropy ($\lambda_r = 0.3$):

$$\mathcal{L} = \frac{1}{|M|} \sum_{t \in M} \text{CE}\!\left(z_t^{(s_{t+1})},\, x_{t+1}\right) + \lambda_r \cdot \frac{1}{|M|} \sum_{t \in M} \text{CE}(r_t,\, s_{t+1})$$

At inference (`predict_next_token`), if $\max_c \text{softmax}(r_t)_c \ge 0.8$ (`confidence_threshold=0.8`), generation hard-routes to the predicted language head; otherwise, it selects $\arg\max$ over concatenated logits $[z_t^{\text{EN}};\, z_t^{\text{KN}}]$.

For the **baseline** model (`BaselineBertModel`), $e_t = E_{\text{sarvam}}(x_t)$, $z_t = W_{\text{sarvam}} h_t$, and $\mathcal{L} = \text{CE}(z_t, x_{t+1})$.

### Hyperparameters and Training Environment

| Component | Configuration | Source |
|---|---|---|
| Trunk | 6 layers, 8 heads, $d_{\text{model}} = 512$, `max_seq_len = 512`, `dropout = 0.1` | `config/model_config.py` |
| Initialization | `bert_init_std=0.02`, `k1_init_std=0.02`, `tag_init_std=0.005`, `router_init_std=0.02` | `config/model_config.py` |
| Optimizer | `AdamW`, $\text{lr} = 2\times 10^{-5}$, `weight_decay = 0.01`, `max_grad_norm = 1.0` | `config/train_config.py`, `train.py` |
| LR Schedule | Cosine decay with linear warmup (`warmup_steps = 600`) | `train.py` |
| Batching | `TokenBudgetBatchSampler` (`target_tokens = 512`, `grad_accum_steps = 8`) | `config/train_config.py`, `scripts/data_utils.py` |
| Epochs & Split | `epochs = 2`, `val_split = 0.05`, `seed = 42` | `config/train_config.py` |
| Distributed | `accelerate` DDP, `2× NVIDIA Tesla T4 (16 GB)` on Kaggle, `mixed_precision = fp16` | `ds_config.yaml` |
| Kannada Tokenizer | SentencePiece Unigram (`vocab_size = 24,000`), `tokenizer/kannada_k1_tokenizer.model` | `scripts/train_k1_tokenizer.py`, `config/paths.py` |

---

## Experimental Setup

- **Baseline (`baseline_sarvam`):** `BaselineBertModel` with `sarvamai/sarvam-1` ($68{,}096$ vocab, native `</s>` EOS ID `2`, `pad_token = eos_token`), $88{,}907{,}776$ parameters.
- **Routed (`routed_bert_k1`):** `KannadaBertModel` with `bert-base-cased` ($28{,}997$ vocab with `<eos>`) + `K1` ($24{,}000$ vocab), $73{,}448{,}450$ parameters.
- **Metrics (`scripts/metrics.py`):** Overall and per-language LM loss, perplexity ($\exp(\min(\text{loss}, 20))$), Top-1/Top-5 token accuracy, router accuracy, code-switch boundary accuracy (`switch_acc` where $s_{t+1} \neq s_t$), and mean router confidence.
- **Validation Schedule:** Mid-training validation every `2,000` steps (`eval_max_batches=50`, shuffled with `seed=42`); final full-set evaluation on $2{,}310{,}971$ tokens (baseline) and $2{,}451{,}163$ tokens (routed).
- **Seeds & Variance:** Single-seed (`42`) run; multi-seed variance/confidence intervals are `TODO`.

---

## Results

### Tokenizer Fertility Benchmark

Evaluated across isolated words, difficult Kannada words/dialogues, monolingual sentences, and mixed EN+KN sentences (curated splits stored in `data/fertility/` and runnable via `scripts/tokenizer_fertility.py`). Lower fertility (tokens per word/sentence) indicates higher compression efficiency.

#### `KannadaBertTokenizer` (`bert-base-cased` + `K1`) vs. `sarvamai/sarvam-1`

| Benchmark Category | Samples | Ours (`BERT` / `K1`) Mean | `sarvamai/sarvam-1` Mean | Ours Median / p90 | Sarvam Median / p90 | Relative Reduction |
|---|---:|---:|---:|---:|---:|---|
| **English Words** | 100 | **2.290** | 2.840 | 1.0 / 6 | 2.0 / 5 | **−19.4%** (`Ours`) |
| **Kannada Words** | 100 | **1.460** | 2.400 | 1.0 / 2 | 2.0 / 4 | **−39.2%** (`Ours`) |
| **English Sentences** | 347 | **9.726** | 10.974 | 9.0 / 12 | 10.0 / 14 | **−11.4%** (`Ours`) |
| **Kannada Sentences** | 390 | **8.977** | 11.977 | 9.0 / 11 | 12.0 / 16 | **−25.0%** (`Ours`) |
| **Mixed EN+KN Sentences** | 520 | 11.363 | **9.929** | 11.0 / 16 | 10.0 / 14 | +14.4% (`Sarvam`) |

These results confirm that `tokenizer/kannada_k1_tokenizer.model` provides substantially stronger Kannada morphological compression than `sarvamai/sarvam-1`. Across all Kannada evaluation splits—spanning isolated words, modern daily sentences, spoken dialects, and classical/literary dialogues—`K1` achieves a **19.1% to 39.2% reduction in Kannada token fertility** compared to `sarvamai/sarvam-1`:
- **Lowest (best) fertility:** **1.460 tokens/word** vs. **2.400** on standard Kannada words (**39.2% reduction**).
- **Mid-range:** **25.0% reduction** on 390 Kannada sentences (`8.977` vs. `11.977` tok/sentence) and **30.0% reduction** on 41 Kannada dialogues (`~2.00` vs. `2.865` tok/word).
- **Highest (hardest) fertility:** **19.1% reduction** (`~3.77` vs. `4.662` tok/word) on dense, long classical/mythological Kannada sentences.

### Language Modeling Validation Summary

| Metric | Baseline (`baseline_sarvam`) | Routed (`routed_bert_k1`) | Delta (Routed − Baseline) | Winner |
|---|---:|---:|---:|---|
| **Total Parameters** | 88,907,776 | **73,448,450** | −15,459,326 (−17.39%) | **Routed** |
| **Peak GPU Memory (MB)** | 2,485.95 | **1,948.38** | −537.57 (−21.62%) | **Routed** |
| **Total Training Time (s)** | **16,337.44** (4.54 h) | 16,868.98 (4.69 h) | +531.54 (+3.25%) | **Baseline** |
| **Final Step (2 epochs)** | 112,728 | 119,036 | +6,308 | — |
| **Val Tokens Evaluated** | 2,310,971 | 2,451,163 | +140,192 | — |
| **Val LM Loss** | **5.1451** | 6.0986 | +0.9535 | **Baseline** |
| **Val Perplexity (PPL)** | **171.60** | 445.23 | +273.64 | **Baseline** |
| **Val Top-1 Token Acc** | **19.57%** | 16.12% | −3.46 pp | **Baseline** |
| **Val Top-5 Acc** | **36.62%** | 28.98% | −7.64 pp | **Baseline** |
| **Val EN Loss / PPL** | **5.2279** / **186.41** | 5.4206 / 226.02 | +0.1927 / +39.61 | **Baseline** |
| **Val EN Acc** | 20.64% | 22.19% | +1.56 pp | *Non-comparable* *(diff. tokenizers)* |
| **Val KN Loss / PPL** | **5.0348** / **153.67** | 7.0512 / 1,154.26 | +2.0164 / +1,000.59 | **Baseline** |
| **Val KN Acc** | **18.15%** | 7.58% | −10.58 pp | **Baseline** |
| **Val Router Acc** | — | **94.12%** | — | — |
| **Val Switch Boundary Acc** | — | **66.84%** | — | — |
| **Val Router Mean Conf** | — | **93.42%** | — | — |

### Side-by-Side Comparison Figures

![Combined Training Dashboard](figures/figures_comparison/cmp06_dashboard.png)
*Figure C6 (`cmp06_dashboard.png`): Full training and validation dashboard comparing `baseline_sarvam` and `routed_bert_k1` across LM loss, token accuracy, per-language loss, and per-language validation accuracy.*

![Loss Comparison](figures/figures_comparison/cmp01_loss.png)
*Figure C1 (`cmp01_loss.png`): Total/LM training loss, EN vs. KN loss trajectories, validation LM loss progression, and start-to-end loss reduction.*

![Perplexity Comparison](figures/figures_comparison/cmp02_perplexity.png)
*Figure C2 (`cmp02_perplexity.png`): Log-scale overall and per-language perplexity trajectories and final validation PPL comparison.*

![Accuracy Comparison](figures/figures_comparison/cmp03_accuracy.png)
*Figure C3 (`cmp03_accuracy.png`): Top-1 token accuracy, Top-5 accuracy, and per-language EN/KN validation accuracy curves.*

![Relative Delta Comparison](figures/figures_comparison/cmp04_delta.png)
*Figure C4 (`cmp04_delta.png`): Relative percentage change and final validation metric comparison (Routed vs. Baseline).*

![Router Signals Comparison](figures/figures_comparison/cmp05_router.png)
*Figure C5 (`cmp05_router.png`): Routed model router accuracy, code-switch boundary accuracy (`switch_acc`), and router cross-entropy loss.*

### Baseline (`sarvamai/sarvam-1`) Individual Analysis

| Figure | Description |
|---|---|
| ![Baseline Dashboard](figures/figures_baseline_individual/fig10_dashboard.png) | **Dashboard (`fig10_dashboard.png`):** Full `baseline_sarvam` training summary (val loss `8.89 → 5.15`, PPL `7,234 → 172`, EN acc `20.6%`, KN acc `18.2%`). |
| ![Baseline Loss](figures/figures_baseline_individual/fig01_loss_overview.png) | **Loss Overview (`fig01_loss_overview.png`):** Total/LM loss and balanced EN vs. KN convergence. |
| ![Baseline PPL](figures/figures_baseline_individual/fig02_perplexity.png) | **Perplexity (`fig02_perplexity.png`):** Log-scale overall and EN/KN perplexity reduction. |
| ![Baseline Accuracy](figures/figures_baseline_individual/fig03_accuracy_overview.png) | **Accuracy Overview (`fig03_accuracy_overview.png`):** Top-1, Top-5, EN, and KN accuracy trajectories and headroom. |
| ![Baseline Optimization](figures/figures_baseline_individual/fig04_optimization.png) | **Optimization (`fig04_optimization.png`):** Cosine LR schedule with 600-step warmup and gradient norm dynamics. |
| ![Baseline Balance](figures/figures_baseline_individual/fig07_language_balance.png) | **Language Balance (`fig07_language_balance.png`):** EN vs. KN training loss parity across steps. |
| ![Baseline Heatmap](figures/figures_baseline_individual/fig06_metric_heatmap.png) | **Error & Z-Score Heatmap (`fig06_metric_heatmap.png`):** Rolling token error and standardized metric evolution. |
| ![Baseline Evolution](figures/figures_baseline_individual/fig09_metric_evolution.png) | **Metric Evolution (`fig09_metric_evolution.png`):** Full z-scored metric trajectory across all logged training steps. |
| ![Baseline Correlation](figures/figures_baseline_individual/fig08_correlation_matrix.png) | **Correlation Matrix (`fig08_correlation_matrix.png`):** Pairwise Pearson correlations across all baseline metrics. |

### Routed (`bert-base-cased` + `K1`) Individual Analysis

| Figure | Description |
|---|---|
| ![Routed Dashboard](figures/figures_routed_individual/fig10_dashboard.png) | **Dashboard (`fig10_dashboard.png`):** Full `routed_bert_k1` summary (val loss `8.56 → 6.10`, router acc `94.1%`, switch acc `66.8%`, EN acc `22.2%`, KN acc `7.6%`). |
| ![Routed Loss](figures/figures_routed_individual/fig01_loss_overview.png) | **Loss Overview (`fig01_loss_overview.png`):** Total, LM, and router loss decomposition plus EN vs. KN divergence. |
| ![Routed PPL](figures/figures_routed_individual/fig02_perplexity.png) | **Perplexity (`fig02_perplexity.png`):** Log-scale overall, EN (`226.02`), and KN (`1,154.26`) perplexity curves. |
| ![Routed Accuracy](figures/figures_routed_individual/fig03_accuracy_overview.png) | **Accuracy Overview (`fig03_accuracy_overview.png`):** Overall Top-1/Top-5 and EN (`22.19%`) vs. KN (`7.58%`) accuracy. |
| ![Routed Router Acc](figures/figures_routed_individual/fig04_router_accuracy.png) | **Router Accuracy (`fig04_router_accuracy.png`):** Next-token script accuracy (`94.12%`), switch-boundary accuracy (`66.84%`), and per-language error. |
| ![Routed Router Conf](figures/figures_routed_individual/fig05_router_confidence.png) | **Router Confidence (`fig05_router_confidence.png`):** Router confidence (`93.42%`), `p(EN)`/`p(KN)` distributions, and routing balance (`0.574` / `0.426`). |
| ![Routed Balance](figures/figures_routed_individual/fig07_language_balance.png) | **Language Balance (`fig07_language_balance.png`):** EN vs. KN loss gap over training. |
| ![Routed Heatmap](figures/figures_routed_individual/fig06_metric_heatmap.png) | **Error & Z-Score Heatmap (`fig06_metric_heatmap.png`):** Rolling token error and standardized metric evolution. |
| ![Routed Evolution](figures/figures_routed_individual/fig09_metric_evolution.png) | **Metric Evolution (`fig09_metric_evolution.png`):** Full z-scored metric evolution including router diagnostics. |
| ![Routed Correlation](figures/figures_routed_individual/fig08_correlation_matrix.png) | **Correlation Matrix (`fig08_correlation_matrix.png`):** Pairwise Pearson correlations across LM and router metrics. |

---

## Analysis and Discussion

1. **The Fertility–Perplexity Paradox:**
   - Although `K1` achieves **39.2% lower Kannada word fertility** than `sarvamai/sarvam-1` ($1.460$ vs. $2.400$), `routed_bert_k1` records higher per-token Kannada perplexity ($1{,}154.26$ vs. $153.67$) and lower Kannada Top-1 accuracy ($7.58\%$ vs. $18.15\%$).
   - Because each `K1` token compresses substantially more Kannada morphological content into a single vocabulary item, predicting the next `K1` token is a harder, higher-entropy prediction step than predicting shorter subword pieces in `sarvam-1`. Per-token PPL is therefore **not directly equivalent** across tokenizers with different fertility; **bits-per-byte (BPB)** is required for a strict cross-tokenizer comparison.
2. **Optimization Asymmetry Across Dual Heads:**
   - In `routed_bert_k1`, `k1_embedding` and `k1_head` only receive gradients on Kannada tokens ($\sim 42.6\%$ of validation tokens, `val_router_p_kn=0.4257`), whereas `baseline_sarvam` updates one shared embedding/LM head on 100% of tokens. At $\text{lr}=2\times 10^{-5}$ for 2 epochs, the specialized `K1` head is under-trained relative to `sarvam-1`.
3. **Parameter, VRAM, and Cross-Tokenizer Caveats:**
   - The **17.4% parameter reduction** (`73.45M` vs. `88.91M`) and **21.6% peak VRAM reduction** (`1,948 MB` vs. `2,486 MB`) come primarily from the smaller combined vocabulary (`52,997` vs. `68,096`), **not** from routing itself; a matched-vocab single-tokenizer baseline would have the same parameter count. Routing's architectural contribution is capping every per-step output projection at $\le 28{,}997$ logits.
   - Similarly, `routed_bert_k1` shows higher raw English Top-1 accuracy (`22.19%` vs. `20.64%`), but because `bert-base-cased` and `sarvamai/sarvam-1` use different tokenizers, raw token accuracy is **not comparable** across them and is not claimed as a win.
4. **Limitations & Threats to Validity:**
   - **GPU Constraints:** Compute limits prevented scaling beyond 2 languages (Kannada–English), multi-seed runs, or $>2$ epochs.
   - **Intrinsic-only Evaluation:** Downstream generation quality remains `TODO` (per-step and validation Bits-per-Byte `bpb`, `en_bpb`, `kn_bpb` logging is now implemented in `scripts/metrics.py` for future runs).
5. **Convergence-Step Comparison (Scaled 1.5L Routed Run vs. Baseline):**
   - Scaling `routed_bert_k1` to a ~1.5 lakh dataset (`178,890` steps, `8.61 h`) improved every metric: overall val loss dropped from `6.0986` (`445.23` PPL) to **`5.8248`** (**`338.59`** PPL), Kannada val loss dropped from `7.0512` (`1,154.26` PPL) to **`6.6762`** (**`793.30`** PPL), English val loss improved to **`5.2161`** (**`184.21`** PPL, `23.31%` acc), and router accuracy reached **`94.26%`** (`67.92%` switch acc).
   - In terms of raw per-token cross-entropy, the routed model required **~3× more steps** (`178.9k` vs. `60k`) to match the baseline's overall loss (`5.82`) and **~18× more steps** (`178.9k` vs. `10k`) on Kannada (`6.68`), while converging faster on English (`5.21` by `40k` steps). Because `K1` encodes **19%–39%** more text per token than `sarvam-1`'s tokenizer and `k1_head` updates only on Kannada tokens, these step ratios reflect higher per-token entropy and split-head optimization rather than a byte-normalized quality gap.

---

## Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/Lakshmeesha-N/language-routed-tokenizer.git
cd language-routed-tokenizer
pip install -r requirements.txt
```

Dependencies (`requirements.txt`): `torch>=2.1.0`, `transformers>=4.40.0`, `accelerate>=0.30.0`, `sentencepiece>=0.2.0`, `datasets>=2.19.0`, `tqdm>=4.66.0`.

### 2. Data Download & Pre-Tokenization

```bash
python -m scripts.download_data --source hf --en-lines <EN_LINES> --kn-lines <KN_LINES>
python -m scripts.pretokenize --mode balanced --kn-lines <KN_LINES> --en-lines <EN_LINES> --out-file data/tokenized/balanced.pt
```
*(Exact `<EN_LINES>` / `<KN_LINES>` used for the `112,728`-step / `119,036`-step dataset: `TODO`.)*

### 3. Training & Evaluation (2× GPU FP16 DDP)

```bash
# Baseline (sarvamai/sarvam-1)
accelerate launch --config_file ds_config.yaml train.py \
  --variant baseline --run-name baseline_sarvam --tokenized-file data/tokenized/balanced.pt

# Language-Routed (bert-base-cased + K1)
accelerate launch --config_file ds_config.yaml train.py \
  --variant routed --run-name routed_bert_k1 --tokenized-file data/tokenized/balanced.pt

# Side-by-side summary comparison
python -m scripts.eval --compare logs/baseline_sarvam_summary.json logs/routed_bert_k1_summary.json
```

Expected runtimes on `2× NVIDIA Tesla T4 (16 GB)` (`fp16` DDP): `16,337.44 s` (~4.54 h) for `baseline_sarvam`; `16,868.98 s` (~4.69 h) for `routed_bert_k1`.

---

## Repository Structure

```text
language-routed-tokenizer/
├── config/
│   ├── model_config.py               # Trunk, initialization, and router hyperparameters
│   ├── paths.py                      # Tokenizer, dataset, checkpoint, and log paths
│   └── train_config.py               # LR, warmup, grad_accum_steps, eval/save intervals
├── models/
│   ├── tokenizer.py                  # KannadaBertTokenizer (BERT+K1) & BaselineBertTokenizer (Sarvam)
│   ├── next_v2_tokenizer.py          # Experimental Qwen + K1 tokenizer stub for v2
│   ├── embedding.py                  # Dual embedding tables + learned EN/KN tag vectors
│   ├── trunk.py                      # 6-layer, 8-head, 512-dim GPT-2 decoder trunk (wte=None)
│   ├── output_head.py                # Dual LM heads, detached router, confidence-gated inference
│   └── model.py                      # KannadaBertModel, BaselineBertModel, build_model()
├── scripts/
│   ├── download_data.py              # Streams HuggingFaceFW/fineweb and ai4bharat/sangraha
│   ├── train_k1_tokenizer.py         # Trains/loads SentencePiece Unigram K1 (vocab=24,000)
│   ├── pretokenize.py                # Builds balanced or file-based .pt token shards
│   ├── data_utils.py                 # TokenBudgetBatchSampler, collator, baseline re-tokenization
│   ├── metrics.py                    # Per-language loss/PPL/acc, router metrics, CSV/JSONL loggers
│   ├── train_utils.py                # Loss dispatch, checkpointing, DDP barriers, text preview
│   ├── eval.py                       # Parameter breakdown, checkpoint eval, summary comparison
│   └── tokenizer_fertility.py        # Cross-tokenizer fertility benchmark (BERT+K1 / Qwen+K1 vs Sarvam)
├── data/
│   └── fertility/                    # Curated EN/KN word, dialogue, sentence & mixed test sets
├── tokenizer/
│   └── kannada_k1_tokenizer.model    # Best custom Kannada SentencePiece Unigram model (24,000 vocab)
├── figures/
│   ├── figures_comparison/           # 6 side-by-side comparison plots (cmp01–cmp06)
│   ├── figures_baseline_individual/  # 9 individual plots for baseline_sarvam
│   └── figures_routed_individual/    # 10 individual plots for routed_bert_k1
├── ds_config.yaml                    # Accelerate 2-GPU FP16 DDP configuration
├── requirements.txt                  # Python dependencies
└── train.py                          # Fault-tolerant distributed training entry point
```

---

## Usage

```bash
# 1. Inspect parameter breakdown
python -m scripts.eval --report-params --variant baseline
python -m scripts.eval --report-params --variant routed

# 2. Evaluate a saved checkpoint
python -m scripts.eval --variant routed --ckpt checkpoints/routed_bert_k1/step119036.pt --data-file data/tokenized/balanced.pt

# 3. Print comparison table
python -m scripts.eval --compare logs/baseline_sarvam_summary.json logs/routed_bert_k1_summary.json

# 4. Run tokenizer fertility benchmark (BERT+K1 vs Sarvam)
python -m scripts.tokenizer_fertility
```

---

## Future Work

1. **Bits-per-Byte (BPB) Evaluation:** Normalize cross-entropy by UTF-8 byte length to compare `K1` and `sarvam-1` fairly despite differing token fertility.
2. **Head-Specific LR & Longer Training:** Increase learning rate or training epochs for `k1_embedding` and `k1_head` to offset fewer Kannada gradient steps.
3. **Multi-Language Expansion (beyond GPU constraints):** Generalize the language router from 2 languages (`EN`, `KN`) to additional Indic languages (e.g., Hindi, Tamil, Telugu) when multi-node GPU compute is available.
4. **Next-v2 Tokenizer (`models/next_v2_tokenizer.py`):** Evaluate replacing `bert-base-cased` with a stronger multilingual base tokenizer paired with `K1` in full end-to-end training.

---

## Citation

```bibtex
@misc{language_routed_tokenizer_2026,
  author       = {TODO},
  title        = {Language-Routed Dual-Vocabulary Language Modeling for Kannada--English},
  year         = {2026},
  howpublished = {\url{https://github.com/Lakshmeesha-N/language-routed-tokenizer}}
}
```

**Referenced Models, Datasets & Tools:**
- `HuggingFaceFW/fineweb` | `ai4bharat/sangraha` (`verified/kan`)
- `sarvamai/sarvam-1` | `bert-base-cased`
- SentencePiece (Kudo & Richardson, 2018) | PyTorch | Hugging Face `transformers` & `accelerate`

---

## License and Acknowledgements

- **License:** `TODO` (add a `LICENSE` file to the repository).
- **Acknowledgements:** Built with PyTorch, Hugging Face `transformers`, `accelerate`, `datasets`, and SentencePiece; trained on dual-GPU Kaggle instances.
