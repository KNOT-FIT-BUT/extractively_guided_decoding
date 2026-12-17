import unittest
from transformers import AutoTokenizer

from extractivelyguidedgeneration.tokens import safe_encode_decode, vocab_token_to_bytes
from extractivelyguidedgeneration.utils import bytes_to_unicode


class TestSafeEncodeDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Load GPT-2 tokenizer. GPT-2 is perfect for testing this because
        it uses Byte-Level BPE, where single tokens can represent raw bytes.
        """
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained("gpt2")

            tokens_2_bytes = vocab_token_to_bytes(
                cls.tokenizer,
                token_id=list(range(len(cls.tokenizer))),
                unicode_to_byte_map={v: k for k, v in bytes_to_unicode().items()}
            )
            cls.bytes_to_tokens = {b: t for t, b in enumerate(tokens_2_bytes)}

            assert len(cls.bytes_to_tokens) == len(tokens_2_bytes)

        except OSError:
            raise unittest.SkipTest("Transformers or internet connection not available")

    def test_basic_clean_text(self):
        """Test that normal, complete text round-trips correctly."""
        text = "Hello world"
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        result = safe_encode_decode(tokens, self.tokenizer)
        self.assertEqual(result, tokens, "Clean text should not be modified")

    def test_partial_byte_at_end(self):
        """
        Test a multi-byte character split at the end.
        The Euro sign '€' is 3 bytes: \xe2\x82\xac.
        """
        euro_bytes = [b'\xe2', b'\x82', b'\xac']
        euro_tokens = [self.bytes_to_tokens[b] for b in euro_bytes][:2]
        to_align = [self.bytes_to_tokens[bytes([b])] for b in b"Hello "] + euro_tokens

        tokens = self.tokenizer.encode("Hello ", add_special_tokens=False)

        results = safe_encode_decode(to_align, self.tokenizer)

        self.assertEqual(results, tokens + euro_tokens, "Should preserve the partial byte tokens at the end")

    def test_partial_byte_at_start(self):
        """
        Test a multi-byte character split at the start.
        The Euro sign '€' is 3 bytes: \xe2\x82\xac.
        """

        euro_bytes = [b'\xe2', b'\x82', b'\xac']
        euro_tokens = [self.bytes_to_tokens[b] for b in euro_bytes][1:]
        to_align = euro_tokens + [self.bytes_to_tokens[bytes([b])] for b in b" world"]

        tokens = self.tokenizer.encode(" world", add_special_tokens=False)

        results = safe_encode_decode(to_align, self.tokenizer)

        self.assertEqual(results, euro_tokens + tokens, "Should preserve the partial byte tokens at the start")

    def test_middle_with_partial_edges(self):
        """
        Combine normalization with edge preservation.
        Input: [Partial] + [Middle] + [Partial]
        """

        euro_bytes = [b'\xe2', b'\x82', b'\xac']
        euro_tokens = [self.bytes_to_tokens[b] for b in euro_bytes]

        middle_text = "Hello"
        middle_tokens = self.tokenizer.encode(middle_text, add_special_tokens=False)

        to_align = euro_tokens[:2] + [self.bytes_to_tokens[bytes([b])] for b in b"Hello"] + euro_tokens[1:]

        results = safe_encode_decode(to_align, self.tokenizer)

        expected = euro_tokens[:2] + middle_tokens + euro_tokens[1:]
        self.assertEqual(results, expected, "Should preserve partial bytes and middle text correctly")


class TestVocabTokenToBytesByteLevel(unittest.TestCase):
    """Tests for vocab_token_to_bytes against a byte-level BPE tokenizer (GPT-2).

    Byte-level BPE encodes every raw byte as one of 256 mapped unicode characters,
    so reconstruction walks each character of the vocab string back through
    ``unicode_to_byte_map``.
    """

    @classmethod
    def setUpClass(cls):
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        except OSError:
            raise unittest.SkipTest("Transformers or internet connection not available")
        cls.unicode_to_byte_map = {v: k for k, v in bytes_to_unicode().items()}

    def test_single_int_returns_bytes(self):
        """A single ``int`` token id returns a single ``bytes`` object, not a list."""
        (token_id,) = self.tokenizer.encode(" Hello", add_special_tokens=False)
        result = vocab_token_to_bytes(self.tokenizer, token_id, self.unicode_to_byte_map)
        self.assertIsInstance(result, bytes)
        self.assertEqual(result, b" Hello")

    def test_list_returns_list_of_bytes(self):
        """A sequence of token ids returns a list of ``bytes`` of equal length."""
        token_ids = self.tokenizer.encode(" Hello world", add_special_tokens=False)
        result = vocab_token_to_bytes(self.tokenizer, token_ids, self.unicode_to_byte_map)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), len(token_ids))
        self.assertEqual(b"".join(result), b" Hello world")

    def test_multibyte_char_split_across_tokens(self):
        """The Euro sign '€' is 3 bytes (\\xe2\\x82\\xac); each tokenizes to one byte token."""
        token_ids = self.tokenizer.encode("€", add_special_tokens=False)
        result = vocab_token_to_bytes(self.tokenizer, token_ids, self.unicode_to_byte_map)
        # Each token is a single raw byte; joining them reproduces the UTF-8 encoding.
        self.assertEqual(b"".join(result), "€".encode("utf-8"))

    def test_casefold_lowers_proper_characters(self):
        (token_id,) = self.tokenizer.encode(" Hello", add_special_tokens=False)
        result = vocab_token_to_bytes(
            self.tokenizer, token_id, self.unicode_to_byte_map, casefold=True
        )
        self.assertEqual(result, b" hello")

    def test_casefold_preserves_partial_utf8_bytes(self):
        """Tokens that decode to partial UTF-8 cannot be casefolded; they pass through unchanged."""
        # Look up the single-byte token for 0xE2 directly (the leading byte of '€'
        # in UTF-8). GPT-2's BPE merges '€' into one 3-byte token at encode time,
        # so we go through the byte-level alphabet instead of through encode.
        byte_to_unicode = bytes_to_unicode()
        token_id = self.tokenizer.convert_tokens_to_ids(byte_to_unicode[0xE2])
        result = vocab_token_to_bytes(
            self.tokenizer, token_id, self.unicode_to_byte_map, casefold=True
        )
        self.assertEqual(result, b"\xe2")


class TestVocabTokenToBytesSentencePiece(unittest.TestCase):
    """Tests for vocab_token_to_bytes against a SentencePiece tokenizer (Gemma 4).

    SentencePiece keeps literal characters, encodes spaces with SPIECE_UNDERLINE
    (U+2581) and represents raw bytes via ``<0xXX>`` fallback tokens. The
    ``unicode_to_byte_map`` argument is not consulted for this branch.
    """

    @classmethod
    def setUpClass(cls):
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-31B-it")
        except OSError:
            raise unittest.SkipTest("Transformers or internet connection not available")
        # Passing an empty map proves the SP branch never consults it.
        cls.unicode_to_byte_map = {}

    def test_single_int_plain_token(self):
        """A bare alphabetic token (no SPIECE_UNDERLINE) decodes to its literal UTF-8 bytes."""
        token_id = self.tokenizer.get_vocab()["Hello"]
        result = vocab_token_to_bytes(self.tokenizer, token_id, self.unicode_to_byte_map)
        self.assertIsInstance(result, bytes)
        self.assertEqual(result, b"Hello")

    def test_spiece_underline_becomes_space(self):
        """The SentencePiece metaspace marker is rewritten to an ASCII space."""
        token_id = self.tokenizer.get_vocab()["▁Hello"]
        result = vocab_token_to_bytes(self.tokenizer, token_id, self.unicode_to_byte_map)
        self.assertEqual(result, b" Hello")

    def test_byte_fallback_token(self):
        """``<0xXX>`` fallback tokens become the single raw byte they encode."""
        # <0x0A> is the newline byte.
        token_id = self.tokenizer.get_vocab()["<0x0A>"]
        result = vocab_token_to_bytes(self.tokenizer, token_id, self.unicode_to_byte_map)
        self.assertEqual(result, b"\n")

    def test_list_returns_list_of_bytes(self):
        vocab = self.tokenizer.get_vocab()
        token_ids = [vocab["Hello"], vocab["▁world"], vocab["<0x0A>"]]
        result = vocab_token_to_bytes(self.tokenizer, token_ids, self.unicode_to_byte_map)
        self.assertEqual(result, [b"Hello", b" world", b"\n"])

    def test_casefold(self):
        token_id = self.tokenizer.get_vocab()["▁Hello"]
        result = vocab_token_to_bytes(
            self.tokenizer, token_id, self.unicode_to_byte_map, casefold=True
        )
        self.assertEqual(result, b" hello")

    def test_round_trip_via_encoded_sequence(self):
        """Concatenating the per-token bytes of an encoded string reproduces it."""
        text = " Hello world\n"
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        result = vocab_token_to_bytes(self.tokenizer, token_ids, self.unicode_to_byte_map)
        self.assertEqual(b"".join(result), text.encode("utf-8"))


if __name__ == '__main__':
    unittest.main()

