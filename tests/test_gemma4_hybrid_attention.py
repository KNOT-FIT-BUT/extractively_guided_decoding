import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from extractivelyguidedgeneration.utils import (
    GEMMA4_HYBRID_ATTENTION_NAME,
    _chunked_global_attention_forward,
    _gemma4_hybrid_attention_forward,
    _register_gemma4_hybrid_attention,
    _repeat_kv,
    select_flash_attention,
)


def dense_reference_attention(query, key, value, attention_mask, scaling, num_key_value_groups, softcap=None):
    """Textbook (non-chunked) attention, matching transformers' eager_attention_forward."""
    key_states = _repeat_kv(key, num_key_value_groups)
    value_states = _repeat_kv(value, num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if softcap is not None:
        attn_weights = attn_weights / softcap
        attn_weights = torch.tanh(attn_weights)
        attn_weights = attn_weights * softcap
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous()


class FakeAttentionModule:
    """Minimal stand-in for a Gemma4TextAttention layer: only the attributes that
    _chunked_global_attention_forward / _gemma4_hybrid_attention_forward read."""

    def __init__(self, head_dim, num_key_value_groups=2, attn_implementation="gemma4_hybrid_attention"):
        self.head_dim = head_dim
        self.num_key_value_groups = num_key_value_groups
        self.config = SimpleNamespace(_attn_implementation=attn_implementation)


class TestChunkedGlobalAttentionCorrectness(unittest.TestCase):
    """
    _chunked_global_attention_forward must match dense (unchunked) attention exactly
    (up to float tolerance): it is the same computation, just tiled to bound memory.
    Chunk sizes are deliberately not divisors of the sequence lengths, to exercise
    ragged final chunks on both the query and key/value axes.
    """

    def setUp(self):
        torch.manual_seed(0)
        self.bsz, self.num_heads, self.num_kv_heads = 2, 8, 4
        self.n_rep = self.num_heads // self.num_kv_heads
        self.q_len = self.kv_len = 211
        self.head_dim = 512
        self.scaling = 1.0  # Gemma4 uses a fixed scaling=1.0 (QK-norm handles scale)
        self.module = FakeAttentionModule(head_dim=self.head_dim, num_key_value_groups=self.n_rep)

        self.query = torch.randn(self.bsz, self.num_heads, self.q_len, self.head_dim)
        self.key = torch.randn(self.bsz, self.num_kv_heads, self.kv_len, self.head_dim)
        self.value = torch.randn(self.bsz, self.num_kv_heads, self.kv_len, self.head_dim)

        causal = torch.triu(torch.ones(self.q_len, self.kv_len, dtype=torch.bool), diagonal=1)
        self.mask = torch.zeros(self.bsz, 1, self.q_len, self.kv_len)
        self.mask.masked_fill_(causal, torch.finfo(torch.float32).min)
        # Simulate right-padding on batch item 1: its last 5 key positions are masked out.
        self.mask[1, :, :, self.kv_len - 5:] = torch.finfo(torch.float32).min

    def _assert_matches_reference(self, softcap, q_chunk_size, kv_chunk_size):
        ref = dense_reference_attention(
            self.query, self.key, self.value, self.mask, self.scaling, self.n_rep, softcap=softcap
        )
        got = _chunked_global_attention_forward(
            self.module, self.query, self.key, self.value, self.mask,
            scaling=self.scaling, softcap=softcap,
            q_chunk_size=q_chunk_size, kv_chunk_size=kv_chunk_size,
        )[0]
        # batch item 1's fully-masked trailing query rows produce 0/0 (NaN) in both
        # the reference and the chunked implementation; only compare the rest.
        self.assertTrue(
            torch.allclose(ref.nan_to_num(0), got.nan_to_num(0), atol=1e-4, rtol=1e-4),
            f"max abs diff={ (ref - got).abs().nan_to_num(0).max().item() }",
        )

    def test_matches_dense_reference_no_softcap(self):
        self._assert_matches_reference(softcap=None, q_chunk_size=37, kv_chunk_size=53)

    def test_matches_dense_reference_with_softcap(self):
        self._assert_matches_reference(softcap=50.0, q_chunk_size=37, kv_chunk_size=53)

    def test_single_chunk_covers_whole_sequence(self):
        """Chunk sizes larger than the sequence degenerate to one iteration each way."""
        self._assert_matches_reference(softcap=None, q_chunk_size=10_000, kv_chunk_size=10_000)

    def test_returns_none_attention_weights(self):
        """Matches the (output, None) contract of FA2/flex_attention (no materialized weights)."""
        _, attn_weights = _chunked_global_attention_forward(
            self.module, self.query, self.key, self.value, self.mask, scaling=self.scaling,
        )
        self.assertIsNone(attn_weights)

    def test_output_shape_is_batch_seq_heads_headdim(self):
        out, _ = _chunked_global_attention_forward(
            self.module, self.query, self.key, self.value, self.mask, scaling=self.scaling,
        )
        self.assertEqual(out.shape, (self.bsz, self.q_len, self.num_heads, self.head_dim))

    def test_no_attention_mask_is_still_causal(self):
        """
        transformers' create_causal_mask does not recognize the custom
        "gemma4_hybrid_attention" implementation name and always calls this function
        with attention_mask=None (see masking_utils._preprocess_mask_arguments), so
        this is the mask shape real model.generate() calls actually use. Passing
        None must NOT mean "no masking" (bidirectional attention) -- it must fall
        back to plain causal masking, derived internally, matching a dense causal
        reference.
        """
        causal_mask = torch.zeros(self.bsz, 1, self.q_len, self.kv_len)
        causal_mask.masked_fill_(
            torch.triu(torch.ones(self.q_len, self.kv_len, dtype=torch.bool), diagonal=1),
            torch.finfo(torch.float32).min,
        )
        ref = dense_reference_attention(self.query, self.key, self.value, causal_mask, self.scaling, self.n_rep)
        got = _chunked_global_attention_forward(
            self.module, self.query, self.key, self.value, None,
            scaling=self.scaling, q_chunk_size=37, kv_chunk_size=53,
        )[0]
        self.assertTrue(torch.allclose(ref, got, atol=1e-4, rtol=1e-4))

    def test_no_attention_mask_during_incremental_decoding(self):
        """
        During cached decoding, query is only the newly generated token(s) while key/
        value span the whole cache (kv_len > q_len). With no explicit mask, every kv
        position is in the past relative to the new query positions, so nothing
        should be masked out.
        """
        q_len, kv_len = 3, 211
        query = torch.randn(self.bsz, self.num_heads, q_len, self.head_dim)
        key = torch.randn(self.bsz, self.num_kv_heads, kv_len, self.head_dim)
        value = torch.randn(self.bsz, self.num_kv_heads, kv_len, self.head_dim)

        ref = dense_reference_attention(query, key, value, None, self.scaling, self.n_rep)
        got = _chunked_global_attention_forward(
            self.module, query, key, value, None,
            scaling=self.scaling, q_chunk_size=2, kv_chunk_size=53,
        )[0]
        self.assertTrue(torch.allclose(ref, got, atol=1e-4, rtol=1e-4))


class TestRepeatKV(unittest.TestCase):
    def test_no_op_when_n_rep_is_one(self):
        x = torch.randn(2, 4, 10, 8)
        self.assertIs(_repeat_kv(x, 1), x)

    def test_expands_and_interleaves_correctly(self):
        batch, num_kv_heads, slen, head_dim, n_rep = 2, 3, 5, 4, 2
        x = torch.randn(batch, num_kv_heads, slen, head_dim)
        out = _repeat_kv(x, n_rep)
        self.assertEqual(out.shape, (batch, num_kv_heads * n_rep, slen, head_dim))
        for kv_head in range(num_kv_heads):
            for rep in range(n_rep):
                self.assertTrue(torch.equal(out[:, kv_head * n_rep + rep], x[:, kv_head]))


class TestGemma4HybridAttentionDispatch(unittest.TestCase):
    """
    _gemma4_hybrid_attention_forward must route sliding-window layers (head_dim<=256)
    to FlashAttention2 and global-attention layers (head_dim>256) to the chunked
    implementation -- without needing a real GPU or flash-attn installed, by mocking
    out flash_attention_forward and _chunked_global_attention_forward.
    """

    def test_head_dim_256_uses_flash_attention(self):
        module = FakeAttentionModule(head_dim=256)
        query = key = value = torch.randn(1, 1, 1, 1)
        with patch("transformers.integrations.flash_attention.flash_attention_forward") as mock_fa:
            mock_fa.return_value = ("fa_output", None)
            result = _gemma4_hybrid_attention_forward(module, query, key, value, None)
        mock_fa.assert_called_once()
        self.assertEqual(result, ("fa_output", None))

    def test_head_dim_512_uses_chunked_attention(self):
        module = FakeAttentionModule(head_dim=512)
        query = key = value = torch.randn(1, 1, 1, 1)
        with patch(
            "extractivelyguidedgeneration.utils._chunked_global_attention_forward"
        ) as mock_chunked:
            mock_chunked.return_value = ("chunked_output", None)
            result = _gemma4_hybrid_attention_forward(module, query, key, value, None)
        mock_chunked.assert_called_once()
        self.assertEqual(result, ("chunked_output", None))

    def test_flash_attention_dispatch_temporarily_overrides_attn_implementation(self):
        """
        flash_attention_forward reads attn_implementation from module.config, not from
        kwargs, so the dispatcher must swap it to "flash_attention_2" for the call and
        restore the original value afterward (module.config is shared across layers).
        """
        module = FakeAttentionModule(head_dim=256, attn_implementation="gemma4_hybrid_attention")
        query = key = value = torch.randn(1, 1, 1, 1)
        seen_impl = {}

        def fake_flash_attention_forward(mod, *args, **kwargs):
            seen_impl["value"] = mod.config._attn_implementation
            return "fa_output", None

        with patch(
            "transformers.integrations.flash_attention.flash_attention_forward",
            side_effect=fake_flash_attention_forward,
        ):
            _gemma4_hybrid_attention_forward(module, query, key, value, None)

        self.assertEqual(seen_impl["value"], "flash_attention_2")
        self.assertEqual(module.config._attn_implementation, "gemma4_hybrid_attention")

    def test_attn_implementation_restored_even_if_flash_attention_raises(self):
        module = FakeAttentionModule(head_dim=256, attn_implementation="gemma4_hybrid_attention")
        query = key = value = torch.randn(1, 1, 1, 1)

        with patch(
            "transformers.integrations.flash_attention.flash_attention_forward",
            side_effect=RuntimeError("boom"),
        ):
            with self.assertRaises(RuntimeError):
                _gemma4_hybrid_attention_forward(module, query, key, value, None)

        self.assertEqual(module.config._attn_implementation, "gemma4_hybrid_attention")


class TestSelectFlashAttention(unittest.TestCase):
    def test_gemma4_models_get_hybrid_attention(self):
        self.assertEqual(
            select_flash_attention("google/gemma-4-31B-it-qat-q4_0-unquantized"),
            GEMMA4_HYBRID_ATTENTION_NAME,
        )
        self.assertEqual(select_flash_attention("google/gemma-4-31B-it"), GEMMA4_HYBRID_ATTENTION_NAME)

    def test_gpt_oss_models_get_flex_attention(self):
        self.assertEqual(select_flash_attention("openai/gpt-oss-20b"), "flex_attention")
        self.assertEqual(select_flash_attention("openai/gpt-oss-120b"), "flex_attention")

    def test_other_models_get_flash_attention_2(self):
        self.assertEqual(select_flash_attention("meta-llama/Llama-3.2-3B-Instruct"), "flash_attention_2")


class TestRegisterGemma4HybridAttention(unittest.TestCase):
    def test_registers_a_valid_attention_implementation(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        name = _register_gemma4_hybrid_attention()
        self.assertEqual(name, GEMMA4_HYBRID_ATTENTION_NAME)
        self.assertIn(name, ALL_ATTENTION_FUNCTIONS.valid_keys())

    def test_is_idempotent(self):
        """Registering twice (e.g. across multiple model loads in one process) must not error."""
        self.assertEqual(_register_gemma4_hybrid_attention(), _register_gemma4_hybrid_attention())


if __name__ == '__main__':
    unittest.main()
