"""Dependency-free UTF-8 byte-level Byte Pair Encoding tokenizer."""
from __future__ import annotations

import base64
import json
import heapq
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

FORMAT_NAME = "development-ai-byte-bpe"
FORMAT_VERSION = 1
DEFAULT_SPECIAL_TOKENS = (
    "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>",
    "<|end_of_turn|>",
)


class ByteBPETokenizer:
    """Reproducible byte-level BPE tokenizer with portable JSON persistence.

    IDs are assigned in this order: configured special tokens, 256 UTF-8 byte
    fallback tokens, then learned merges in training order.
    """

    def __init__(
        self,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        merges: Sequence[tuple[int, int]] = (),
        token_bytes: Sequence[bytes] | None = None,
    ) -> None:
        if isinstance(special_tokens, (str, bytes)):
            raise TypeError("special_tokens must be a sequence of token strings, not one string.")
        self._special_tokens = tuple(special_tokens)
        self._validate_special_tokens(self._special_tokens)
        self._special_to_id = {token: i for i, token in enumerate(self._special_tokens)}
        self._special_count = len(self._special_tokens)
        self._token_bytes = list(token_bytes) if token_bytes is not None else [
            bytes((value,)) for value in range(256)
        ]
        normalized_merges: list[tuple[int, int]] = []
        for pair in merges:
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(value) is not int for value in pair)):
                raise ValueError("Every merge must be a pair of integer token IDs.")
            normalized_merges.append((pair[0], pair[1]))
        self._merges = normalized_merges
        self._validate_model_state()
        self._special_pattern = self._build_special_pattern(self._special_tokens)

    @staticmethod
    def _build_special_pattern(tokens: Sequence[str]):
        if not tokens:
            return None
        return re.compile(
            "(" + "|".join(re.escape(token) for token in sorted(tokens, key=len, reverse=True)) + ")"
        )

    @staticmethod
    def _validate_special_tokens(tokens: Sequence[str]) -> None:
        if any(not isinstance(token, str) or not token for token in tokens):
            raise ValueError("Special tokens must be non-empty strings.")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Special tokens must be unique.")

    def _validate_model_state(self) -> None:
        if any(not isinstance(token, bytes) or not token for token in self._token_bytes):
            raise ValueError("Vocabulary entries must be non-empty byte strings.")
        base = [bytes((value,)) for value in range(256)]
        if self._token_bytes[:256] != base:
            raise ValueError("The first 256 vocabulary entries must be byte fallbacks.")
        if len(self._token_bytes) != 256 + len(self._merges):
            raise ValueError("Vocabulary and merge table lengths do not match.")
        offset = self._special_count
        for i, (left, right) in enumerate(self._merges):
            new_id = offset + 256 + i
            if left < offset or right < offset or left >= new_id or right >= new_id:
                raise ValueError(f"Merge {i} references an unavailable token ID.")
            expected = self._token_bytes[left - offset] + self._token_bytes[right - offset]
            if self._token_bytes[256 + i] != expected:
                raise ValueError(f"Merge {i} does not match its vocabulary token.")

    @property
    def special_tokens(self) -> tuple[str, ...]:
        return self._special_tokens

    @property
    def special_token_ids(self) -> dict[str, int]:
        return dict(self._special_to_id)

    @property
    def vocab_size(self) -> int:
        return self._special_count + len(self._token_bytes)

    @property
    def merge_count(self) -> int:
        return len(self._merges)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 512,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> "ByteBPETokenizer":
        """Learn deterministic BPE merges from a corpus of Unicode strings."""
        if isinstance(special_tokens, (str, bytes)):
            raise TypeError("special_tokens must be a sequence of token strings, not one string.")
        special = tuple(special_tokens)
        cls._validate_special_tokens(special)
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer.")
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be an integer.")
        minimum = len(special) + 256
        if vocab_size < minimum:
            raise ValueError(f"vocab_size must be at least {minimum}.")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")

        corpus = list(texts)
        if not corpus:
            raise ValueError("Training corpus is empty.")
        if any(not isinstance(text, str) for text in corpus):
            raise TypeError("Every training item must be a string.")

        pattern = cls._build_special_pattern(special)
        sequences: list[list[int]] = []
        offset = len(special)
        for text in corpus:
            parts = pattern.split(text) if pattern else [text]
            for part in parts:
                if part and part not in special:
                    sequences.append([offset + byte for byte in part.encode("utf-8")])

        token_bytes = [bytes((value,)) for value in range(256)]
        merges: list[tuple[int, int]] = []
        while len(token_bytes) + offset < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            maximum = max(counts.values())
            if maximum < min_frequency:
                break
            pair = min(pair for pair, count in counts.items() if count == maximum)
            left, right = pair
            merged_id = offset + len(token_bytes)
            token_bytes.append(token_bytes[left - offset] + token_bytes[right - offset])
            merges.append(pair)
            sequences = [cls._merge_sequence(seq, pair, merged_id) for seq in sequences]

        return cls(special_tokens=special, merges=merges, token_bytes=token_bytes)

    @staticmethod
    def _merge_sequence(
        sequence: Sequence[int], pair: tuple[int, int], merged_id: int
    ) -> list[int]:
        left, right = pair
        result: list[int] = []
        i = 0
        while i < len(sequence):
            if i + 1 < len(sequence) and sequence[i] == left and sequence[i + 1] == right:
                result.append(merged_id)
                i += 2
            else:
                result.append(sequence[i])
                i += 1
        return result

    def _encode_segment(self, raw: bytes) -> list[int]:
        """Encode one ordinary-text segment with a rank-priority merge queue.

        A linked-index representation avoids rescanning the full token list for
        every learned merge. Heap entries are invalidated lazily after edits.
        """
        if not raw:
            return []
        offset = self._special_count
        token_ids = [offset + value for value in raw]
        count = len(token_ids)
        if not self._merges or count < 2:
            return token_ids

        ranks: dict[tuple[int, int], int] = {}
        for rank, pair in enumerate(self._merges):
            ranks.setdefault(pair, rank)

        previous = [i - 1 for i in range(count)]
        following = [i + 1 if i + 1 < count else -1 for i in range(count)]
        alive = [True] * count
        versions = [0] * count
        queue: list[tuple[int, int, int, int]] = []

        def offer(left_index: int) -> None:
            if left_index < 0 or not alive[left_index]:
                return
            right_index = following[left_index]
            if right_index < 0 or not alive[right_index]:
                return
            rank = ranks.get((token_ids[left_index], token_ids[right_index]))
            if rank is not None:
                heapq.heappush(queue, (
                    rank, left_index, versions[left_index], versions[right_index]
                ))

        for index in range(count - 1):
            offer(index)

        while queue:
            rank, left_index, left_version, right_version = heapq.heappop(queue)
            if not alive[left_index] or versions[left_index] != left_version:
                continue
            right_index = following[left_index]
            if right_index < 0 or not alive[right_index] or versions[right_index] != right_version:
                continue
            if ranks.get((token_ids[left_index], token_ids[right_index])) != rank:
                continue

            token_ids[left_index] = offset + 256 + rank
            versions[left_index] += 1
            alive[right_index] = False
            versions[right_index] += 1
            next_index = following[right_index]
            following[left_index] = next_index
            if next_index >= 0:
                previous[next_index] = left_index

            offer(previous[left_index])
            offer(left_index)

        result: list[int] = []
        index = 0
        while index >= 0:
            if alive[index]:
                result.append(token_ids[index])
            index = following[index]
        return result

    def encode(self, text: str) -> list[int]:
        """Encode text, treating configured marker strings as special tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not text:
            return []
        parts = self._special_pattern.split(text) if self._special_pattern else [text]
        result: list[int] = []
        for part in parts:
            if not part:
                continue
            special_id = self._special_to_id.get(part)
            if special_id is not None:
                result.append(special_id)
            else:
                result.extend(self._encode_segment(part.encode("utf-8")))
        return result

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode token IDs, validating IDs and UTF-8 boundaries."""
        pieces: list[str] = []
        pending = bytearray()

        def flush() -> None:
            if pending:
                try:
                    pieces.append(pending.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    raise ValueError("Token IDs do not form valid UTF-8 text.") from exc
                pending.clear()

        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("Every token ID must be an integer.")
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Token ID {token_id} is outside the vocabulary.")
            if token_id < self._special_count:
                flush()
                pieces.append(self._special_tokens[token_id])
            else:
                pending.extend(self._token_bytes[token_id - self._special_count])
        flush()
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        """Write a versioned JSON tokenizer artifact atomically."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "special_tokens": list(self._special_tokens),
            "token_bytes_base64": [base64.b64encode(token).decode("ascii") for token in self._token_bytes],
            "merges": [list(pair) for pair in self._merges],
        }
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        """Load and validate a versioned JSON tokenizer artifact."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read tokenizer file: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer file must contain a JSON object.")
        if payload.get("format") != FORMAT_NAME or payload.get("version") != FORMAT_VERSION:
            raise ValueError("Unsupported tokenizer file format or version.")
        try:
            special = payload["special_tokens"]
            encoded = payload["token_bytes_base64"]
            raw_merges = payload["merges"]
            if not isinstance(special, list) or not isinstance(encoded, list) or not isinstance(raw_merges, list):
                raise TypeError("Tokenizer fields must be lists.")
            token_bytes = [base64.b64decode(value, validate=True) for value in encoded]
            merges: list[tuple[int, int]] = []
            for pair in raw_merges:
                if (
                    not isinstance(pair, list) or len(pair) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
                ):
                    raise TypeError("Every merge must be a pair of integer token IDs.")
                merges.append((pair[0], pair[1]))
            return cls(special_tokens=special, merges=merges, token_bytes=token_bytes)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid tokenizer file: {exc}") from exc
