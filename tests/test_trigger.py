import unittest
from unittest.mock import MagicMock, PropertyMock

import torch

from extractivelyguidedgeneration.trigger import (
    AfterGenerationTrigger,
    AfterTokenGenerationTrigger,
    AfterStringGenerationTrigger,
    get_default_trigger,
)


class TestAfterTokenGenerationTrigger(unittest.TestCase):
    """Tests for AfterTokenGenerationTrigger."""

    def test_trigger_activates_when_token_present(self):
        trigger = AfterTokenGenerationTrigger(token_id=42)
        input_ids = torch.tensor([1, 2, 42, 5])
        self.assertTrue(trigger(input_ids))

    def test_trigger_does_not_activate_when_token_absent(self):
        trigger = AfterTokenGenerationTrigger(token_id=42)
        input_ids = torch.tensor([1, 2, 3, 5])
        self.assertFalse(trigger(input_ids))

    def test_trigger_stays_active_after_token_seen(self):
        trigger = AfterTokenGenerationTrigger(token_id=42)

        # First call without the target token
        self.assertFalse(trigger(torch.tensor([1, 2, 3])))
        # Second call with the target token
        self.assertTrue(trigger(torch.tensor([1, 2, 42])))
        # Third call without the target token — should still return True because seen=True
        self.assertTrue(trigger(torch.tensor([1, 2, 3])))

    def test_trigger_with_single_element_tensor(self):
        trigger = AfterTokenGenerationTrigger(token_id=7)
        self.assertTrue(trigger(torch.tensor([7])))

    def test_trigger_with_empty_tensor(self):
        trigger = AfterTokenGenerationTrigger(token_id=7)
        self.assertFalse(trigger(torch.tensor([])))

    def test_token_id_stored(self):
        trigger = AfterTokenGenerationTrigger(token_id=99)
        self.assertEqual(trigger.token_id, 99)


class TestAfterStringGenerationTrigger(unittest.TestCase):
    """Tests for AfterStringGenerationTrigger."""

    def setUp(self):
        self.tokenizer = MagicMock()

    def test_trigger_activates_when_string_present(self):
        self.tokenizer.decode.return_value = "Hello world, this is a test"
        trigger = AfterStringGenerationTrigger("world", self.tokenizer)

        input_ids = torch.tensor([[1, 2, 3]])
        self.assertTrue(trigger(input_ids))

    def test_trigger_does_not_activate_when_string_absent(self):
        self.tokenizer.decode.return_value = "Hello, this is a test"
        trigger = AfterStringGenerationTrigger("world", self.tokenizer)

        input_ids = torch.tensor([[1, 2, 3]])
        self.assertFalse(trigger(input_ids))

    def test_trigger_stays_active_after_string_seen(self):
        trigger = AfterStringGenerationTrigger("target", self.tokenizer)

        # First call: string not present
        self.tokenizer.decode.return_value = "no match here"
        self.assertFalse(trigger(torch.tensor([[1, 2]])))

        # Second call: string present
        self.tokenizer.decode.return_value = "found the target string"
        self.assertTrue(trigger(torch.tensor([[1, 2, 3]])))

        # Third call: string not present, but seen is True
        self.tokenizer.decode.return_value = "no match here"
        self.assertTrue(trigger(torch.tensor([[1, 2, 3, 4]])))

    def test_decode_called_with_correct_args(self):
        self.tokenizer.decode.return_value = "decoded text"
        trigger = AfterStringGenerationTrigger("decoded", self.tokenizer)

        input_ids = torch.tensor([[10, 20, 30]])
        trigger(input_ids)

        self.tokenizer.decode.assert_called_once()
        call_args, call_kwargs = self.tokenizer.decode.call_args
        self.assertTrue(torch.equal(call_args[0], input_ids[0]))
        self.assertEqual(call_kwargs, {"skip_special_tokens": False})

    def test_target_string_stored(self):
        trigger = AfterStringGenerationTrigger("my_target", self.tokenizer)
        self.assertEqual(trigger.target_string, "my_target")

    def test_tokenizer_stored(self):
        trigger = AfterStringGenerationTrigger("x", self.tokenizer)
        self.assertIs(trigger.tokenizer, self.tokenizer)

    def test_substring_match(self):
        """Trigger should activate on substring match, not just exact match."""
        self.tokenizer.decode.return_value = "prefix<|start|>assistant<|channel|>final<|message|>suffix"
        trigger = AfterStringGenerationTrigger("<|start|>assistant<|channel|>final<|message|>", self.tokenizer)
        self.assertTrue(trigger(torch.tensor([[1]])))

    def test_empty_target_string_always_matches(self):
        self.tokenizer.decode.return_value = "any text"
        trigger = AfterStringGenerationTrigger("", self.tokenizer)
        self.assertTrue(trigger(torch.tensor([[1]])))


class TestGetDefaultTrigger(unittest.TestCase):
    """Tests for get_default_trigger factory function."""

    def _make_tokenizer(self, name_or_path):
        tokenizer = MagicMock(spec=['name_or_path', 'decode', 'convert_tokens_to_ids'])
        type(tokenizer).name_or_path = PropertyMock(return_value=name_or_path)
        return tokenizer

    def test_gpt_oss_120b_returns_string_trigger(self):
        tokenizer = self._make_tokenizer("openai/gpt-oss-120b")
        trigger = get_default_trigger(tokenizer)
        self.assertIsInstance(trigger, AfterStringGenerationTrigger)
        self.assertEqual(trigger.target_string, "<|start|>assistant<|channel|>final<|message|>")

    def test_gpt_oss_20b_returns_string_trigger(self):
        tokenizer = self._make_tokenizer("openai/gpt-oss-20b")
        trigger = get_default_trigger(tokenizer)
        self.assertIsInstance(trigger, AfterStringGenerationTrigger)
        self.assertEqual(trigger.target_string, "<|start|>assistant<|channel|>final<|message|>")

    def test_qwen3_8b_returns_token_trigger(self):
        tokenizer = self._make_tokenizer("Qwen/Qwen3-8B")
        tokenizer.convert_tokens_to_ids.return_value = 151668  # mock </think> token id
        trigger = get_default_trigger(tokenizer)
        self.assertIsInstance(trigger, AfterTokenGenerationTrigger)
        tokenizer.convert_tokens_to_ids.assert_called_once_with("</think>")
        self.assertEqual(trigger.token_id, 151668)

    def test_qwen3_5_9b_returns_token_trigger(self):
        tokenizer = self._make_tokenizer("Qwen/Qwen3.5-9B")
        tokenizer.convert_tokens_to_ids.return_value = 12345
        trigger = get_default_trigger(tokenizer)
        self.assertIsInstance(trigger, AfterTokenGenerationTrigger)
        self.assertEqual(trigger.token_id, 12345)

    def test_gemma_4_returns_token_trigger(self):
        tokenizer = self._make_tokenizer("google/gemma-4-31B-it")
        tokenizer.convert_tokens_to_ids.return_value = 200002  # mock <channel|> token id
        trigger = get_default_trigger(tokenizer)
        self.assertIsInstance(trigger, AfterTokenGenerationTrigger)
        tokenizer.convert_tokens_to_ids.assert_called_once_with("<channel|>")
        self.assertEqual(trigger.token_id, 200002)

    def test_gemma_convert_tokens_to_ids_non_int_raises(self):
        """If convert_tokens_to_ids returns a non-int (e.g. None for unknown token), the assertion should fail."""
        tokenizer = self._make_tokenizer("google/gemma-4-31B-it")
        tokenizer.convert_tokens_to_ids.return_value = None
        with self.assertRaises(AssertionError):
            get_default_trigger(tokenizer)

    def test_unknown_tokenizer_returns_always_true_lambda(self):
        tokenizer = self._make_tokenizer("some-unknown/model")
        trigger = get_default_trigger(tokenizer)
        # Should be a callable that always returns True
        self.assertTrue(callable(trigger))
        self.assertNotIsInstance(trigger, AfterGenerationTrigger)
        self.assertTrue(trigger(torch.tensor([1, 2, 3])))
        self.assertTrue(trigger(torch.tensor([])))

    def test_qwen_convert_tokens_to_ids_non_int_raises(self):
        """If convert_tokens_to_ids returns a non-int (e.g. a list), the assertion should fail."""
        tokenizer = self._make_tokenizer("Qwen/Qwen3-8B")
        tokenizer.convert_tokens_to_ids.return_value = [151668]  # list instead of int
        with self.assertRaises(AssertionError):
            get_default_trigger(tokenizer)


if __name__ == "__main__":
    unittest.main()


