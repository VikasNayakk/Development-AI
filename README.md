# Development AI

Independent AI model research and implementation. The project is intended to own its tokenizer, model architecture, training pipeline, weights, inference runtime, and local API. It must not rely on a third-party pretrained language model or hosted inference API.

## Current milestone: Tokenizer Engineering

The first component is a dependency-free UTF-8 byte-level Byte Pair Encoding (BPE) tokenizer in `src/development_ai_tokenizer/`.

### Guarantees

- 256 byte fallback tokens can represent every UTF-8 string, including Hindi and emoji.
- Reserved control tokens receive stable IDs before byte tokens.
- BPE merges are learned from the supplied corpus with deterministic tie-breaking.
- Vocabulary size includes special tokens and the 256 byte fallback tokens.
- Tokenizer files use a versioned JSON format and validate their merge table when loaded.
- No pretrained tokenizer, pretrained model weights, hosted API, or runtime dependency is used.

### Install locally

```bash
python -m pip install -e .
```

### Train a tokenizer

```bash
development-ai-tokenizer train --input path/to/training.txt --output artifacts/tokenizer.json --vocab-size 4096 --min-frequency 2
```

### Encode and decode

```bash
development-ai-tokenizer encode --tokenizer artifacts/tokenizer.json --text "Hello नमस्ते 🤖"
development-ai-tokenizer decode --tokenizer artifacts/tokenizer.json --ids '[110, 111, 112]'
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

The tokenizer is a foundation, not a complete language model. Dataset preparation, model architecture, training engine, trained weights, inference, local API, and application integration remain separate milestones.
