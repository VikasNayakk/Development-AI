"""Command-line interface for the Development AI tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bpe import ByteBPETokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="development-ai-tokenizer",
        description="Train and use the independent byte-level BPE tokenizer.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train from a UTF-8 text file.")
    train.add_argument("--input", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--vocab-size", type=int, default=512)
    train.add_argument("--min-frequency", type=int, default=2)

    encode = commands.add_parser("encode", help="Encode text to token IDs.")
    encode.add_argument("--tokenizer", required=True, type=Path)
    encode.add_argument("--text", required=True)

    decode = commands.add_parser("decode", help="Decode a JSON array of token IDs.")
    decode.add_argument("--tokenizer", required=True, type=Path)
    decode.add_argument("--ids", required=True, help='JSON list, e.g. "[110, 111, 112]"')
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "train":
        source = args.input.read_text(encoding="utf-8")
        tokenizer = ByteBPETokenizer.train(
            [source], vocab_size=args.vocab_size, min_frequency=args.min_frequency
        )
        tokenizer.save(args.output)
        print(json.dumps({
            "saved_to": str(args.output),
            "vocab_size": tokenizer.vocab_size,
            "merge_count": tokenizer.merge_count,
        }, ensure_ascii=False))
        return 0

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    if args.command == "encode":
        print(json.dumps(tokenizer.encode(args.text), ensure_ascii=False))
        return 0

    ids = json.loads(args.ids)
    if not isinstance(ids, list):
        raise SystemExit("--ids must be a JSON array.")
    print(tokenizer.decode(ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
