from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from development_ai_tokenizer import ByteBPETokenizer


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trip_ascii_hindi_and_emoji(self) -> None:
        tokenizer = ByteBPETokenizer.train(
            ["hello hello", "नमस्ते दुनिया", "AI 🤖🚀"], vocab_size=420
        )
        for sample in ["Hello, world!", "नमस्ते दुनिया", "AI 🤖🚀", "", "line 1\nline 2"]:
            with self.subTest(sample=sample):
                self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_special_tokens_are_single_ids(self) -> None:
        tokenizer = ByteBPETokenizer.train(["hello world"], vocab_size=300)
        encoded = tokenizer.encode("<|user|>hello<|end_of_turn|>")
        self.assertEqual(encoded[0], tokenizer.special_token_ids["<|user|>"])
        self.assertEqual(encoded[-1], tokenizer.special_token_ids["<|end_of_turn|>"])
        self.assertEqual(tokenizer.decode(encoded), "<|user|>hello<|end_of_turn|>")

    def test_training_does_not_learn_inside_special_markers(self) -> None:
        tokenizer = ByteBPETokenizer.train(
            ["<|user|>hello<|assistant|>hello"], vocab_size=400, min_frequency=1
        )
        text = "<|user|>hello<|assistant|>hello"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.encode("<|user|>")[0], tokenizer.special_token_ids["<|user|>"])

    def test_save_load_preserves_encoding(self) -> None:
        tokenizer = ByteBPETokenizer.train(
            ["repeat repeat repeat", "नमस्ते नमस्ते"], vocab_size=430
        )
        sample = "repeat नमस्ते 🤖"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = ByteBPETokenizer.load(path)
        self.assertEqual(loaded.encode(sample), tokenizer.encode(sample))
        self.assertEqual(loaded.decode(loaded.encode(sample)), sample)
        self.assertEqual(loaded.vocab_size, tokenizer.vocab_size)

    def test_training_is_deterministic(self) -> None:
        corpus = ["abc abc abc", "cab cab", "नमस्ते नमस्ते"]
        first = ByteBPETokenizer.train(corpus, vocab_size=380)
        second = ByteBPETokenizer.train(corpus, vocab_size=380)
        self.assertEqual(first.encode("abc cab"), second.encode("abc cab"))
        self.assertEqual(first.merge_count, second.merge_count)

    def test_repeated_pairs_are_merged(self) -> None:
        tokenizer = ByteBPETokenizer.train(["abababab"], vocab_size=270)
        self.assertGreater(tokenizer.merge_count, 0)
        self.assertLess(len(tokenizer.encode("abababab")), 8)

    def test_invalid_training_configuration(self) -> None:
        with self.assertRaises(ValueError):
            ByteBPETokenizer.train(["data"], vocab_size=100)
        with self.assertRaises(ValueError):
            ByteBPETokenizer.train(["data"], min_frequency=0)
        with self.assertRaises(ValueError):
            ByteBPETokenizer.train([])

    def test_invalid_ids_and_types_are_rejected(self) -> None:
        tokenizer = ByteBPETokenizer()
        with self.assertRaises(ValueError):
            tokenizer.decode([-1])
        with self.assertRaises(ValueError):
            tokenizer.decode([tokenizer.vocab_size])
        with self.assertRaises(TypeError):
            tokenizer.decode([True])

    def test_malformed_model_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"format": "wrong", "version": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ByteBPETokenizer.load(path)


    def test_priority_encoder_matches_sequential_reference(self) -> None:
        import random
        rng = random.Random(20261130)
        alphabet = "abc नम 🤖"
        corpora = [
            ["abababab", "aaaaabbbb", "abcabcabc"],
            ["नमस्ते नमस्ते", "हिंदी 🤖 हिंदी", "abc नम abc"],
        ]
        for corpus in corpora:
            tokenizer = ByteBPETokenizer.train(corpus, vocab_size=430, min_frequency=1)
            for _ in range(60):
                sample = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 45)))
                parts = tokenizer._special_pattern.split(sample) if tokenizer._special_pattern else [sample]
                expected = []
                for part in parts:
                    if not part:
                        continue
                    special_id = tokenizer.special_token_ids.get(part)
                    if special_id is not None:
                        expected.append(special_id)
                        continue
                    sequence = [len(tokenizer.special_tokens) + b for b in part.encode("utf-8")]
                    for rank, pair in enumerate(tokenizer._merges):
                        sequence = tokenizer._merge_sequence(
                            sequence, pair, len(tokenizer.special_tokens) + 256 + rank
                        )
                    expected.extend(sequence)
                self.assertEqual(tokenizer.encode(sample), expected, sample)

    def test_merge_constructor_rejects_non_integer_ids(self) -> None:
        with self.assertRaises(ValueError):
            ByteBPETokenizer(merges=[(10.5, 11)])
        with self.assertRaises(ValueError):
            ByteBPETokenizer(merges=[(True, 11)])

    def test_special_tokens_reject_a_single_string_argument(self) -> None:
        with self.assertRaises(TypeError):
            ByteBPETokenizer(special_tokens="<|user|>")
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train(["data"], special_tokens="<|user|>")

    def test_marker_only_corpus_keeps_byte_fallback(self) -> None:
        tokenizer = ByteBPETokenizer.train(["<|user|><|assistant|>"], vocab_size=300)
        self.assertEqual(tokenizer.merge_count, 0)
        sample = "नमस्ते 🤖"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)


if __name__ == "__main__":
    unittest.main()
