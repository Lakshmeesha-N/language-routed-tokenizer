"""
Next-v2 Tokenizer (Archived / Future Upgrade): KannadaQwenTokenizer
===================================================================
Preserved from tokenization.ipynb for future v2 scaling experiments where
Qwen/Qwen3-4B (151k vocab) replaces bert-base-cased (29k vocab) as the
English/general side paired with the custom K1 Kannada tokenizer.

Not used in the active v1 training pipeline.
"""

import re
import sentencepiece as spm
from transformers import AutoTokenizer

KANNADA_RANGE = re.compile(r"[\u0C80-\u0CFF]+")

TAG_QWEN = 0
TAG_K1 = 1


class KannadaQwenTokenizer:
    """Future v2 script-routed tokenizer: Qwen/Qwen3-4B + custom K1 Kannada."""

    def __init__(self, qwen_model_name: str = "Qwen/Qwen3-4B", k1_model_path: str = "kannada_k1_tokenizer.model"):
        self.qwen_tok = AutoTokenizer.from_pretrained(qwen_model_name)
        self.k1_tok = spm.SentencePieceProcessor(model_file=k1_model_path)
        self.qwen_vocab_size = len(self.qwen_tok)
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
                piece_ids = self.qwen_tok.encode(chunk, add_special_tokens=False)
                combined_ids.extend(piece_ids)
                tags.extend([TAG_QWEN] * len(piece_ids))

        return (combined_ids, tags) if return_tags else combined_ids

    def decode(self, ids: list[int], tags: list[int], skip_special_tokens: bool = True) -> str:
        text_parts = []
        buffer_qwen, buffer_k1 = [], []

        def flush():
            if buffer_qwen:
                piece = self.qwen_tok.decode(
                    buffer_qwen,
                    skip_special_tokens=skip_special_tokens,
                    clean_up_tokenization_spaces=False,
                ).strip()
                if piece:
                    text_parts.append(piece)
                buffer_qwen.clear()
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
                    token_str = self.qwen_tok.convert_ids_to_tokens([tid])[0]
                    if token_str in self.qwen_tok.all_special_tokens:
                        continue

            if tag == TAG_K1:
                if buffer_qwen:
                    flush()
                buffer_k1.append(tid)
            else:
                if buffer_k1:
                    flush()
                buffer_qwen.append(tid)
        flush()

        return " ".join(text_parts)
