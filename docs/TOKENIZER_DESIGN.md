# Tokenizer Design

## Algorithm

The initial tokenizer uses byte-level Byte Pair Encoding (BPE). Training begins with 256 byte symbols. It counts adjacent token-ID pairs, selects the most frequent pair, and appends a merged token. Equal-frequency pairs are resolved by numeric pair IDs for deterministic training.

## ID layout

1. Special tokens in configured order.
2. Byte fallback IDs for values 0 through 255.
3. Learned merge tokens in training order.

The default markers provide padding, sequence boundaries, and system/user/assistant/tool roles.

## Unicode behavior

Text is encoded to UTF-8 before tokenization. This supports Hindi, emoji, and other scripts without unknown characters. Decoding validates UTF-8 and rejects invalid token-ID sequences.

## Encoding performance

The encoder uses a rank-priority heap and linked token positions. It processes the earliest available learned merge first, lazily discards stale heap entries, and updates only neighboring pairs after a merge. This avoids rescanning the entire token sequence once for every learned merge. The benchmark compares the optimized implementation with the original sequential merge encoder and verifies that token IDs are identical before reporting timings.

## Persistence

The JSON artifact records a format name, schema version, special tokens, base64-encoded vocabulary byte strings, and ordered merge pairs. Loading validates the base byte tokens, merge references, and concatenated bytes.

## Scope and limitations

This is an initial reference implementation optimized for correctness and auditability, not maximum throughput. Encoding currently replays the merge list sequentially. A faster priority-queue encoder, streaming corpus loader, tokenizer evaluation, and benchmarks can follow after correctness is established. A tokenizer does not create language understanding by itself; it must be paired with a trained model.
