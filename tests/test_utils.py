import unittest

from extractivelyguidedgeneration.utils import TokenBudgetTruncate, distribute_token_budget


class CharTokenizer:
    """
    Tokenizer surrogate with one token per character, so that a token budget is directly readable
    as a character budget in the assertions.
    """

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


class TestDistributeTokenBudget(unittest.TestCase):

    def test_empty(self):
        self.assertEqual(distribute_token_budget([], 100), [])

    def test_all_parts_fit(self):
        self.assertEqual(distribute_token_budget([10, 20, 30], 100), [10, 20, 30])

    def test_equal_split(self):
        self.assertEqual(distribute_token_budget([100, 100, 100], 30), [10, 10, 10])

    def test_remainder_is_not_lost(self):
        budgets = distribute_token_budget([100, 100, 100], 31)
        self.assertEqual(sum(budgets), 31)
        self.assertEqual(sorted(budgets), [10, 10, 11])

    def test_unused_budget_is_redistributed(self):
        # The short part needs 5, the remaining 55 are split between the two longer ones.
        self.assertEqual(distribute_token_budget([5, 50, 200], 60), [5, 27, 28])

    def test_order_of_parts_is_kept(self):
        self.assertEqual(distribute_token_budget([200, 5, 50], 60), [28, 5, 27])

    def test_no_part_is_cut_below_equal_share(self):
        lengths = [1, 2, 3, 500, 1000]
        budget = 100
        budgets = distribute_token_budget(lengths, budget)
        equal_share = budget // len(lengths)
        for length, part_budget in zip(lengths, budgets):
            self.assertGreaterEqual(part_budget, min(length, equal_share))
        self.assertEqual(sum(budgets), budget)

    def test_zero_budget(self):
        self.assertEqual(distribute_token_budget([10, 20], 0), [0, 0])


class TestTokenBudgetTruncate(unittest.TestCase):

    def setUp(self):
        self.tokenizer = CharTokenizer()
        self.truncate = TokenBudgetTruncate({"dummy": self.tokenizer})

    def test_disabled_budget(self):
        self.assertEqual(self.truncate("abcdef", tokenizer_name="dummy"), "abcdef")
        self.assertEqual(self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=None), "abcdef")

    def test_none_value(self):
        self.assertIsNone(self.truncate(None, tokenizer_name="dummy", number_of_tokens=3))

    def test_shorter_than_budget_is_untouched(self):
        self.assertEqual(self.truncate("abc", tokenizer_name="dummy", number_of_tokens=10), "abc")
        self.assertEqual(self.truncate("abc", tokenizer_name="dummy", number_of_tokens=3), "abc")

    def test_direction_right_keeps_beginning(self):
        self.assertEqual(self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=3), "abc")
        self.assertEqual(self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=3, direction="right"), "abc")

    def test_direction_left_keeps_end(self):
        self.assertEqual(self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=3, direction="left"), "def")

    def test_zero_budget(self):
        self.assertEqual(self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=0), "")

    def test_sequence_shares_the_budget(self):
        res = self.truncate(["x" * 10, "y" * 10, "z" * 10], tokenizer_name="dummy", number_of_tokens=9)
        self.assertEqual(res, ["xxx", "yyy", "zzz"])

    def test_sequence_is_equally_distributed(self):
        res = self.truncate(["a" * 5, "b" * 50, "c" * 200], tokenizer_name="dummy", number_of_tokens=60)
        self.assertEqual(res, ["a" * 5, "b" * 27, "c" * 28])
        self.assertEqual(sum(len(part) for part in res), 60)

    def test_sequence_direction_left(self):
        res = self.truncate(["abcdef", "123456"], tokenizer_name="dummy", number_of_tokens=4, direction="left")
        self.assertEqual(res, ["ef", "56"])

    def test_sequence_with_non_string_items(self):
        # Non string items must be passed through, so that a template renders them the same way as
        # without the filter.
        self.assertEqual(self.truncate(["abcdef", None], tokenizer_name="dummy", number_of_tokens=2),
                         ["ab", None])

    def test_generator_input(self):
        res = self.truncate((part for part in ["abcdef", "123456"]), tokenizer_name="dummy",
                            number_of_tokens=4)
        self.assertEqual(res, ["ab", "12"])

    def test_negative_budget(self):
        with self.assertRaises(ValueError):
            self.truncate("abc", tokenizer_name="dummy", number_of_tokens=-1)

    def test_unknown_direction(self):
        with self.assertRaises(ValueError):
            self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=2, direction="middle")

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            self.truncate("abcdef", tokenizer_name="dummy", number_of_tokens=2, backend="tiktoken")

    def test_preloaded_tokenizer_is_used(self):
        # An unknown tokenizer name would have to be loaded from the hub, the preloaded one must not.
        counting_tokenizer = CharTokenizer()
        calls = []
        counting_tokenizer.encode = lambda text, add_special_tokens=False: calls.append(text) or [ord(c) for c in text]

        truncate = TokenBudgetTruncate({"preloaded": counting_tokenizer})
        self.assertEqual(truncate("abcdef", tokenizer_name="preloaded", number_of_tokens=2), "ab")
        self.assertEqual(calls, ["abcdef"])


class TestTokenBudgetTruncateWithRealTokenizer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Only this test case needs transformers, the filter itself is tested with a surrogate.
        try:
            from transformers import AutoTokenizer
            cls.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        except (ImportError, OSError):
            raise unittest.SkipTest("Transformers or internet connection not available")

        cls.truncate = TokenBudgetTruncate({"gpt2": cls.tokenizer})

    def test_budget_is_respected(self):
        text = "The quick brown fox jumps over the lazy dog. " * 50
        for number_of_tokens in (1, 7, 50):
            for direction in ("right", "left"):
                with self.subTest(number_of_tokens=number_of_tokens, direction=direction):
                    res = self.truncate(text, tokenizer_name="gpt2", number_of_tokens=number_of_tokens,
                                        direction=direction)
                    self.assertLessEqual(len(self.tokenizer.encode(res, add_special_tokens=False)),
                                         number_of_tokens)
                    self.assertIn(res, text)

    def test_direction(self):
        text = "The quick brown fox jumps over the lazy dog."
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        self.assertEqual(self.truncate(text, tokenizer_name="gpt2", number_of_tokens=4),
                         self.tokenizer.decode(tokens[:4]))
        self.assertEqual(self.truncate(text, tokenizer_name="gpt2", number_of_tokens=4, direction="left"),
                         self.tokenizer.decode(tokens[-4:]))

    def test_sequence_shares_the_budget(self):
        parts = ["short text", "a bit longer text than the first one", "the longest text of them all, " * 10]
        tokenized = [self.tokenizer.encode(part, add_special_tokens=False) for part in parts]
        budgets = distribute_token_budget([len(tokens) for tokens in tokenized], 20)

        res = self.truncate(parts, tokenizer_name="gpt2", number_of_tokens=20)

        self.assertEqual(res, [part if len(tokens) <= budget else self.tokenizer.decode(tokens[:budget])
                               for part, tokens, budget in zip(parts, tokenized, budgets)])
        # The shortest part fits into its equal share, so it must not be truncated at all.
        self.assertEqual(res[0], parts[0])
        self.assertLess(len(res[2]), len(parts[2]))

if __name__ == '__main__':
    unittest.main()
