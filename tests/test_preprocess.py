import os
import tempfile
from pathlib import Path
import numpy as np
import pytest
from cs336_basics.tokenizer import BPETokenizer
from cs336_basics.preprocess import process_corpus


@pytest.fixture
def tmp_path():
    """Safe temporary directory fixture across Windows and Linux."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def create_mock_tokenizer(merges=None, special_tokens=None):
    """
    Helper to construct a simple BPETokenizer with 256 byte tokens,
    optional merges, and optional special tokens.
    """
    vocab = {i: bytes([i]) for i in range(256)}
    merges = merges or []
    special_tokens = special_tokens or []

    for pair in merges:
        new_id = len(vocab)
        vocab[new_id] = pair[0] + pair[1]

    for st in special_tokens:
        vocab[len(vocab)] = st.encode("utf-8")

    return BPETokenizer(vocab, merges, special_tokens)


def test_bpe_merge_crossing_chunk_boundary(tmp_path: Path):
    """
    Test that a BPE merge (b + c -> bc) crossing a 1MB chunk boundary
    is correctly merged as a single token and matches full-corpus encoding.
    """
    tokenizer = create_mock_tokenizer(
        merges=[(b"b", b"c")],
        special_tokens=["<|endoftext|>"],
    )

    chunk_size = 1024 * 1024  # 1 MB
    # Chunk 1 ends with 'b', Chunk 2 begins with 'c'
    # 'a' repeated (chunk_size - 1) times + 'b' -> exactly chunk_size characters
    text = "a" * (chunk_size - 1) + "b" + "c<|endoftext|>tail story."

    input_txt = tmp_path / "bpe_boundary.txt"
    output_bin = tmp_path / "bpe_boundary.bin"
    input_txt.write_text(text, encoding="utf-8")

    process_corpus(str(input_txt), str(output_bin), tokenizer, chunk_size_mb=1)

    actual = np.fromfile(str(output_bin), dtype=np.uint16).tolist()
    expected = tokenizer.encode(text)

    # In full encoding, 'b' (98) and 'c' (99) are merged into token 256 (b'bc')
    # Special token <|endoftext|> is token 257
    assert actual == expected, f"Token mismatch across chunk boundary! Actual length {len(actual)} vs Expected {len(expected)}"


def test_special_token_crossing_chunk_boundary(tmp_path: Path):
    """
    Test that a special token (<|endoftext|>) straddling a 1MB chunk boundary
    is correctly preserved as an atomic special token ID.
    """
    tokenizer = create_mock_tokenizer(
        merges=[],
        special_tokens=["<|endoftext|>"],
    )

    chunk_size = 1024 * 1024  # 1 MB
    # '<|endoftext|>' has length 13.
    # Put '<|endo' (6 chars) at the end of chunk 1, and 'ftext|>' (7 chars) at start of chunk 2.
    prefix_len = chunk_size - 6
    text = "a" * prefix_len + "<|endoftext|>" + "tail story after special token.<|endoftext|>"

    input_txt = tmp_path / "special_boundary.txt"
    output_bin = tmp_path / "special_boundary.bin"
    input_txt.write_text(text, encoding="utf-8")

    process_corpus(str(input_txt), str(output_bin), tokenizer, chunk_size_mb=1)

    actual = np.fromfile(str(output_bin), dtype=np.uint16).tolist()
    expected = tokenizer.encode(text)

    special_token_id = tokenizer.byte_to_id[b"<|endoftext|>"]
    assert special_token_id in actual, "Atomic special token ID was not found in processed output!"
    assert actual == expected, f"Token mismatch for split special token! Actual length {len(actual)} vs Expected {len(expected)}"


def test_preprocess_invariants(tmp_path: Path):
    """
    Verify binary file size invariants, round-trip decoding, and uint16 ID ranges.
    """
    tokenizer = create_mock_tokenizer(
        merges=[(b"t", b"h"), (b"th", b"e")],
        special_tokens=["<|endoftext|>"],
    )

    sentence1 = "Once upon a time in a small village, the sun was shining bright.<|endoftext|>\n"
    sentence2 = "A little boy went to the forest with his dog.<|endoftext|>\n"
    text = (sentence1 + sentence2) * 100

    input_txt = tmp_path / "invariants.txt"
    output_bin = tmp_path / "invariants.bin"
    input_txt.write_text(text, encoding="utf-8")

    process_corpus(str(input_txt), str(output_bin), tokenizer, chunk_size_mb=1)

    # 1. Binary file is readable via np.fromfile uint16
    tokens = np.fromfile(str(output_bin), dtype=np.uint16)
    expected_tokens = np.array(tokenizer.encode(text), dtype=np.uint16)

    # 2. binary file bytes == token_count * 2
    file_bytes = output_bin.stat().st_size
    assert file_bytes == len(tokens) * 2, f"Binary size {file_bytes} != {len(tokens) * 2}"

    # 3. Token IDs match direct encode and decode recovers text
    np.testing.assert_array_equal(tokens, expected_tokens)
    decoded = tokenizer.decode(tokens.tolist())
    assert decoded == text, "Decoded text from binary does not match source text!"

    # 4. Max token ID < 65536
    assert (tokens < 65536).all(), "Token IDs exceed uint16 range!"
