"""
KannadaBERT & Baseline BERT Tokenizers
======================================
KannadaBertTokenizer routes Kannada Unicode chunks (U+0C80-U+0CFF) to the
custom SentencePiece K1 tokenizer (tag=1) and everything else to bert-base-cased
(tag=0), keeping raw overlapping token IDs and disambiguating via tags.

BaselineBertTokenizer uses bert-base-cased alone (with <eos>) for the unrouted
normal baseline model.
"""

import glob
import os
import re
import sentencepiece as spm
from transformers import AutoTokenizer

KANNADA_RANGE = re.compile(r"[\u0C80-\u0CFF]+")

TAG_BERT = 0
TAG_K1 = 1


def _resolve_k1_model_path(preferred: str) -> str:
    """Return the K1 .model path, falling back to local or /kaggle/input search."""
    if preferred and os.path.exists(preferred):
        return preferred
    for pattern in ("**/*.model", "/kaggle/input/**/*.model"):
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find K1 .model file. Searched: {preferred}, workspace, and /kaggle/input/"
    )


def _add_eos_token(bert_tok) -> int:
    """Register <eos> on a BERT tokenizer if not already present and return its ID."""
    if bert_tok.eos_token != "<eos>":
        num_added = bert_tok.add_special_tokens({"eos_token": "<eos>"})
        if num_added not in (0, 1):
            raise RuntimeError(f"Expected 0 or 1 added token, got {num_added}")
    return bert_tok.eos_token_id


class KannadaBertTokenizer:
    """Script-routed dual tokenizer: bert-base-cased (English/other) + K1 (Kannada)."""

    def __init__(self, bert_model_name: str = "bert-base-cased", k1_model_path: str | None = None):
        k1_path = _resolve_k1_model_path(k1_model_path or "")
        self.bert_tok = AutoTokenizer.from_pretrained(bert_model_name)
        self.bert_tok.model_max_length = 10**9  # avoid >512 warning; pretokenize filters length
        self.eos_token_id = _add_eos_token(self.bert_tok)
        self.pad_token_id = self.bert_tok.pad_token_id

        self.k1_tok = spm.SentencePieceProcessor(model_file=k1_path)

        self.bert_vocab_size = len(self.bert_tok)
        self.k1_vocab_size = self.k1_tok.get_piece_size()

    def _split_by_script(self, text: str) -> list[tuple[str, str]]:
        chunks = []
        pos = 0
        for match in KANNADA_RANGE.finditer(text):
            start, end = match.span()
            other_end = start
            while other_end > pos and text[other_end - 1] == " ":
                other_end -= 1
            if other_end > pos:
                chunks.append(("other", text[pos:other_end]))
            chunks.append(("kannada", text[other_end:end]))
            pos = end
        if pos < len(text):
            chunks.append(("other", text[pos:]))
        return chunks

    def encode(self, text: str, return_tags: bool = False):
        combined_ids = []
        tags = []
        for chunk_tag, chunk in self._split_by_script(text):
            if not chunk:
                continue
            if chunk_tag == "kannada":
                piece_ids = self.k1_tok.encode(chunk, out_type=int)
                combined_ids.extend(piece_ids)
                tags.extend([TAG_K1] * len(piece_ids))
            else:
                piece_ids = self.bert_tok.encode(chunk, add_special_tokens=False)
                combined_ids.extend(piece_ids)
                tags.extend([TAG_BERT] * len(piece_ids))

        return (combined_ids, tags) if return_tags else combined_ids

    def decode(self, ids: list[int], tags: list[int], skip_special_tokens: bool = True) -> str:
        text_parts = []
        buffer_bert, buffer_k1 = [], []

        def flush():
            if buffer_bert:
                piece = self.bert_tok.decode(
                    buffer_bert, skip_special_tokens=skip_special_tokens
                ).strip()
                if piece:
                    text_parts.append(piece)
                buffer_bert.clear()
            if buffer_k1:
                piece = self.k1_tok.decode(buffer_k1).strip()
                if piece:
                    text_parts.append(piece)
                buffer_k1.clear()

        for tid, tag in zip(ids, tags):
            if skip_special_tokens:
                if tag == TAG_K1:
                    if self.k1_tok.is_control(tid) or self.k1_tok.is_unknown(tid):
                        continue
                else:
                    token_str = self.bert_tok.convert_ids_to_tokens([tid])[0]
                    if token_str in self.bert_tok.all_special_tokens:
                        continue

            if tag == TAG_K1:
                if buffer_bert:
                    flush()
                buffer_k1.append(tid)
            else:
                if buffer_k1:
                    flush()
                buffer_bert.append(tid)
        flush()

        return " ".join(text_parts)

    def piece_of(self, tid: int, tag: int) -> str:
        if tag == TAG_K1:
            return self.k1_tok.id_to_piece(tid)
        return self.bert_tok.convert_ids_to_tokens([tid])[0]


class BaselineBertTokenizer:
    """Standard single-vocabulary baseline tokenizer (default: sarvamai/sarvam-1)."""

    def __init__(self, bert_model_name: str = "sarvamai/sarvam-1"):
        self.bert_tok = AutoTokenizer.from_pretrained(bert_model_name)
        self.bert_tok.model_max_length = 10**9
        self.eos_token_id = (
            self.bert_tok.eos_token_id
            if self.bert_tok.eos_token_id is not None
            else _add_eos_token(self.bert_tok)
        )
        if self.bert_tok.pad_token_id is None:
            self.bert_tok.pad_token = self.bert_tok.eos_token
        self.pad_token_id = self.bert_tok.pad_token_id
        self.bert_vocab_size = len(self.bert_tok)

    def encode(self, text: str, return_tags: bool = False):
        ids = self.bert_tok.encode(text, add_special_tokens=False)
        if return_tags:
            return ids, [TAG_BERT] * len(ids)
        return ids

    def decode(self, ids: list[int], tags: list[int] | None = None, skip_special_tokens: bool = True) -> str:
        return self.bert_tok.decode(ids, skip_special_tokens=skip_special_tokens).strip()

    def piece_of(self, tid: int, tag: int = TAG_BERT) -> str:
        return self.bert_tok.convert_ids_to_tokens([tid])[0]
