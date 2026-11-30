"""Small reproducible benchmark for tokenizer encode throughput.

Run from the repository root with:
    PYTHONPATH=src python benchmarks/benchmark_tokenizer.py
The sequential encoder is kept only as a baseline for this benchmark.
"""
from __future__ import annotations

import json
import statistics
import time

from development_ai_tokenizer import ByteBPETokenizer


def sequential_encode(tokenizer: ByteBPETokenizer, text: str) -> list[int]:
    """Reference implementation matching the original merge-by-merge encoder."""
    output: list[int] = []
    offset = len(tokenizer.special_tokens)
    parts = tokenizer._special_pattern.split(text) if tokenizer._special_pattern else [text]
    for part in parts:
        if not part:
            continue
        special_id = tokenizer.special_token_ids.get(part)
        if special_id is not None:
            output.append(special_id)
            continue
        sequence = [offset + byte for byte in part.encode("utf-8")]
        for rank, pair in enumerate(tokenizer._merges):
            sequence = tokenizer._merge_sequence(sequence, pair, offset + 256 + rank)
        output.extend(sequence)
    return output


def median_seconds(function, repeats: int = 5) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> None:
    corpus = [
        ("Development AI tokenizer benchmark. नमस्ते दुनिया! 🤖🚀\n" * 400),
        ("Local model engineering: tokenizer, training, inference. " * 400),
    ]
    train_start = time.perf_counter()
    tokenizer = ByteBPETokenizer.train(corpus, vocab_size=1024, min_frequency=2)
    train_seconds = time.perf_counter() - train_start
    sample = ("Development AI tokenizer benchmark. नमस्ते 🤖🚀 " * 200)

    fast = tokenizer.encode(sample)
    baseline = sequential_encode(tokenizer, sample)
    if fast != baseline:
        raise RuntimeError("Optimized encoder differs from sequential reference output.")

    optimized_seconds = median_seconds(lambda: tokenizer.encode(sample))
    sequential_seconds = median_seconds(lambda: sequential_encode(tokenizer, sample))
    report = {
        "vocab_size": tokenizer.vocab_size,
        "merge_count": tokenizer.merge_count,
        "sample_utf8_bytes": len(sample.encode("utf-8")),
        "encoded_token_count": len(fast),
        "training_seconds": round(train_seconds, 6),
        "optimized_encode_median_seconds": round(optimized_seconds, 6),
        "sequential_encode_median_seconds": round(sequential_seconds, 6),
        "speedup_ratio": round(sequential_seconds / optimized_seconds, 2)
        if optimized_seconds else None,
        "outputs_identical": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
