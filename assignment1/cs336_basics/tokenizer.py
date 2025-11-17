from typing import Iterable, Iterator, List
import re
import json

class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.bytes_to_id = {b: i for i, b in vocab.items()}
        self.merge_dict = {pair: i for i, pair in enumerate(self.merges)}
        # 把 special_tokens 赋到词汇表中
        if special_tokens is not None:
            for special_token in special_tokens:
                special_token = special_token.encode("utf-8")
                if special_token not in self.bytes_to_id:
                    self.vocab[len(self.vocab)] = special_token
                    self.bytes_to_id[special_token] = len(self.vocab)

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None) -> "Tokenizer":
        # 读取 vocab
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            raw_vocab = json.load(f)
        vocab = {int(v): k.encode("utf-8") for k, v in raw_vocab.items()}
        # 读取 merges
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n\r")
                if not line or " " not in line:
                    continue
                a, b = line.split(" ", 1)
                merges.append((a.encode("utf-8"), b.encode("utf-8")))
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _encode_without_special_tokens(self, text: str) -> list[int]:
        # 单字节拆分
        text_bytes = text.encode("utf-8")
        tokens = [bytes([b]) for b in text_bytes]

        while True:
            i = 0
            idx = -1
            min_id = 1e6
            have_merge = False
            while i < len(tokens) - 1:
                pair = (tokens[i], tokens[i + 1])
                if pair in self.merge_dict and self.merge_dict[pair] < min_id:
                    have_merge = True
                    idx = i
                    min_id = self.merge_dict[pair]
                i += 1
            if have_merge:
                tokens[idx] = tokens[idx] + tokens[idx + 1]
                del tokens[idx + 1]
            else:
                break

        ids = [self.bytes_to_id[t] for t in tokens]
        return ids

    def _split_newlines(self, text: str) -> list[str]:
        parts = re.split(r'(\n)(?=[^\n])', text)
        return [p for p in parts if p]

    def encode(self, text: str) -> list[int]:
        # 用 special tokens 分割文本
        if self.special_tokens is not None:
            # 构建正则，匹配任意一个 special token
            sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "(" + "|".join(re.escape(tok) for tok in sorted_tokens) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]

        result_ids: List[int] = []

        for part in parts:
            if self.special_tokens is not None and part in self.special_tokens:
                token_bytes = part.encode("utf-8")
                result_ids.append(self.bytes_to_id[token_bytes])
            elif part:
                # 先拆分换行符，再进入 BPE merge
                subparts = self._split_newlines(part)
                for subpart in subparts:
                    result_ids.extend(self._encode_without_special_tokens(subpart))

        return result_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            for token_id in self.encode(text):
                yield token_id

    def decode(self, ids: list[int]) -> str:
        replacement = b"\xef\xbf\xbd"
        tokens = [self.vocab.get(i, replacement) for i in ids]
        text_bytes = b"".join(tokens)
        return text_bytes.decode("utf-8", errors="replace")
