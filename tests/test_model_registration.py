import unittest
from unittest.mock import MagicMock, PropertyMock

from extractivelyguidedgeneration.process_output import OutputProcessor
from extractivelyguidedgeneration.trigger import (
    AfterStringGenerationTrigger,
    AfterTokenGenerationTrigger,
    get_default_trigger,
)
from extractivelyguidedgeneration.utils import (
    GEMMA4_HYBRID_ATTENTION_NAME,
    OLMO3_MODELS,
    OLMO3_NO_REASONING_MODELS,
    OLMO3_THINKING_MODELS,
    select_flash_attention,
    turn_off_chat_template_reasoning_variables,
)

# Every model this code base is expected to run. A model has to be registered at
# several dispatch points keyed by exact name; being registered at one and not
# another is the failure these tests exist to catch, because most of the missing
# halves fail silently (a fall-through default) rather than loudly.
THINKING_MODELS = frozenset({
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-9B",
    "google/gemma-4-31B-it",
    "QuantTrio/gemma-4-31B-it-AWQ",
    "google/gemma-4-31B-it-qat-q4_0-unquantized",
}) | OLMO3_THINKING_MODELS

NON_THINKING_MODELS = frozenset({
    "Qwen/Qwen2.5-0.5B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "kosbu/Llama-3.3-70B-Instruct-AWQ",
}) | OLMO3_NO_REASONING_MODELS

ALL_MODELS = THINKING_MODELS | NON_THINKING_MODELS


def _make_tokenizer(name_or_path):
    """Tokenizer stand-in: the dispatch reads name_or_path and resolves token ids."""
    tokenizer = MagicMock(spec=["name_or_path", "decode", "convert_tokens_to_ids"])
    type(tokenizer).name_or_path = PropertyMock(return_value=name_or_path)
    tokenizer.convert_tokens_to_ids.return_value = 42
    return tokenizer


class TestReasoningVariablesRegistration(unittest.TestCase):
    """turn_off_chat_template_reasoning_variables raises on unknown models, so every
    model we intend to run must be registered there or the task dies at start-up."""

    def test_every_known_model_is_registered(self):
        for model in sorted(ALL_MODELS):
            with self.subTest(model=model):
                turn_off_chat_template_reasoning_variables(model)

    def test_non_thinking_models_need_no_variables(self):
        for model in sorted(NON_THINKING_MODELS):
            with self.subTest(model=model):
                self.assertEqual({}, turn_off_chat_template_reasoning_variables(model))

    def test_thinking_models_ask_for_reasoning_to_be_disabled(self):
        for model in sorted(THINKING_MODELS):
            with self.subTest(model=model):
                self.assertNotEqual({}, turn_off_chat_template_reasoning_variables(model))

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            turn_off_chat_template_reasoning_variables("some/unregistered-model")


class TestAttentionDispatch(unittest.TestCase):
    """select_flash_attention matches "gemma-4" as a SUBSTRING, so any newly added
    model whose name happens to contain it would silently be routed into the
    hand-written chunked attention."""

    def test_only_gemma4_gets_the_custom_kernel(self):
        for model in sorted(ALL_MODELS):
            with self.subTest(model=model):
                impl = select_flash_attention(model)
                if "gemma-4" in model:
                    self.assertEqual(GEMMA4_HYBRID_ATTENTION_NAME, impl)
                else:
                    self.assertNotEqual(GEMMA4_HYBRID_ATTENTION_NAME, impl)

    def test_olmo3_uses_stock_flash_attention(self):
        for model in sorted(OLMO3_MODELS):
            with self.subTest(model=model):
                self.assertEqual("flash_attention_2", select_flash_attention(model))


class TestThinkingDispatchIsConsistent(unittest.TestCase):
    """A thinking model needs both a trigger that waits for the end of the reasoning
    block and an OutputProcessor that can strip it. Having one without the other
    leaks reasoning into the prediction, or applies guidance to the reasoning."""

    def test_thinking_models_get_a_real_trigger(self):
        for model in sorted(THINKING_MODELS):
            with self.subTest(model=model):
                trigger = get_default_trigger(_make_tokenizer(model))
                self.assertIsInstance(trigger, (AfterTokenGenerationTrigger, AfterStringGenerationTrigger))

    def test_non_thinking_models_fall_through_to_always_on(self):
        for model in sorted(NON_THINKING_MODELS):
            with self.subTest(model=model):
                trigger = get_default_trigger(_make_tokenizer(model))
                self.assertNotIsInstance(trigger, (AfterTokenGenerationTrigger, AfterStringGenerationTrigger))

    def test_thinking_models_can_strip_their_reasoning(self):
        for model in sorted(THINKING_MODELS):
            with self.subTest(model=model):
                processor = OutputProcessor(_make_tokenizer(model))
                self.assertTrue(
                    processor.harmony_enc is not None or processor.start_think_token is not None,
                    f"{model} has a thinking trigger but no way to strip the thinking block",
                )


class TestOlmo3Registration(unittest.TestCase):
    """Olmo 3 specifics, kept separate so a change to the checkpoint ids is obvious."""

    def test_the_two_variant_sets_are_disjoint(self):
        self.assertEqual(frozenset(), OLMO3_NO_REASONING_MODELS & OLMO3_THINKING_MODELS)

    def test_union_is_exposed(self):
        self.assertEqual(OLMO3_NO_REASONING_MODELS | OLMO3_THINKING_MODELS, OLMO3_MODELS)

    def test_instruct_variants_need_no_chat_template_variables(self):
        for model in sorted(OLMO3_NO_REASONING_MODELS):
            with self.subTest(model=model):
                self.assertEqual({}, turn_off_chat_template_reasoning_variables(model))

    def test_think_variants_reuse_the_qwen_think_tokens(self):
        for model in sorted(OLMO3_THINKING_MODELS):
            with self.subTest(model=model):
                tokenizer = _make_tokenizer(model)
                get_default_trigger(tokenizer)
                tokenizer.convert_tokens_to_ids.assert_called_with("</think>")


if __name__ == "__main__":
    unittest.main()
