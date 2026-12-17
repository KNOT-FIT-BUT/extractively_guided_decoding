import unicodedata
from functools import lru_cache
import re
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Union

import torch


def safe_in(sub: str, s: str) -> bool:
    """
    Safe in doing unicode normalization.

    :param sub: substring to be checked
    :param s: string against the substring chack is performed
    :return: True if substring
        False if not substring or sub is empty string
    """
    if not sub:
        # An empty prediction is not a meaningful substring match; Python's
        # default `"" in s == True` would otherwise artificially inflate
        # substring-rate metrics for empty/missing predictions.
        return False
    sub_norm = unicodedata.normalize("NFC", sub)
    s_norm = unicodedata.normalize("NFC", s)
    return sub_norm in s_norm


@lru_cache
def bytes_to_unicode():
    """
    TAKEN FROM HUGGINGFACE GPT2 TOKENIZER
    -------------------------------------------
    Returns list of utf-8 byte and a mapping to unicode strings. We specifically avoids mapping to whitespace/control
    characters the bpe code barfs on.

    The reversible bpe codes work on unicode strings. This means you need a large # of unicode characters in your vocab
    if you want to avoid UNKs. When you're at something like a 10B token dataset you end up needing around 5K for
    decent coverage. This is a significant percentage of your normal, say, 32K bpe vocab. To avoid that, we want lookup
    tables between utf-8 bytes and unicode strings.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


# Olmo 3.1 (AI2). Registered as sets rather than inline literals because the same
# names are needed in trigger.py and process_output.py, and a single typo spread
# over three modules is the failure mode this avoids.
#
# CONFIRM THESE IDS against the checkpoints you actually pull -- every dispatch in
# this package is an exact-string match on ``model``/``tokenizer.name_or_path``,
# and turn_off_chat_template_reasoning_variables raises on an unknown name, so a
# wrong id fails loudly at start-up rather than silently mid-grid.
OLMO3_NO_REASONING_MODELS = frozenset({
    "allenai/Olmo-3.1-32B-Instruct",
    "allenai/Olmo-3.1-7B-Instruct",
})

# The Think variants wrap reasoning in <think>...</think>, the same framing Qwen 3
# uses, so they reuse the Qwen code paths in trigger.py / process_output.py.
OLMO3_THINKING_MODELS = frozenset({
    "allenai/Olmo-3.1-32B-Think",
    "allenai/Olmo-3-7B-Think",
})

OLMO3_MODELS = OLMO3_NO_REASONING_MODELS | OLMO3_THINKING_MODELS


def turn_off_chat_template_reasoning_variables(model) -> dict:
    """
    Provides variables that could be used tokenizer.apply_chat_template arguments to turn off
    reasoning for given model.

    :param model: The model for which to provide the variables.
    :return: A dictionary containing the variables.
    """

    if model in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
        # gpt-oss always reasons; the lowest available effort is the closest to "off"
        return {"reasoning_effort": "low"}
    elif model in {"Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"}:
        return {"enable_thinking": False}
    elif model in {"google/gemma-4-31B-it", "QuantTrio/gemma-4-31B-it-AWQ", "google/gemma-4-31B-it-qat-q4_0-unquantized"}:
        return {"enable_thinking": False}
    elif model in OLMO3_THINKING_MODELS:
        # Olmo 3.1 Think may not honour enable_thinking in its chat template;
        # check the rendered prompt before trusting a no-reasoning run of a Think
        # checkpoint.
        return {"enable_thinking": False}
    elif model in OLMO3_NO_REASONING_MODELS or model in {"Qwen/Qwen2.5-0.5B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.3-70B-Instruct", "kosbu/Llama-3.3-70B-Instruct-AWQ"}:
        # models without reasoning
        return {}
    else:
        raise ValueError(f"Unknown model {model}. Cannot determine how to turn off chat template reasoning variables.")

# Models where the natural chat-turn terminator is NOT what tokenizer.eos_token /
# generation_config.eos_token_id resolves to. Without this override, generation
# stops on a later doc-level eos and any text the model emits between the two
# (typically a stray "\n") leaks into the decoded prediction after special-token
# removal — breaking exact-match evaluation.
_GENERATION_EOS_OVERRIDE = {
    "Qwen/Qwen3.5-9B":       "<|im_end|>",
    # NOTE: Olmo 3.1 deliberately has no entry here, and adding one by analogy with
    # the Qwen line above would break it. Its template borrows ChatML's <|im_start|> /
    # <|im_end|> markers, and a mid-conversation assistant turn does end with
    # <|im_end|> -- but the model ends a turn it GENERATES with <|endoftext|>, which
    # is what generation_config.eos_token_id already resolves to: a generated reply
    # ends with 'OK<|endoftext|>'.
    "google/gemma-4-31B-it": "<turn|>",
    "openai/gpt-oss-20b":    "<|return|>",
    "openai/gpt-oss-120b":   "<|return|>",
}


def resolve_generation_eos_token(model, tokenizer) -> int:
    """
    Resolve the single token id that actually terminates generation.

    The extractive automaton ending must be a token that ``model.generate`` treats
    as a stop token, otherwise the constraint forces a token that does not end the
    sequence: generation then runs past the automaton's terminal node (off
    distribution / crash). We therefore take the ending from the model's
    ``generation_config`` rather than blindly from ``tokenizer.eos_token_id``.

    When the generation config lists several stop tokens we prefer the
    tokenizer's eos if it is among them (the natural chat-turn terminator, i.e.
    the most in-distribution choice) and otherwise fall back to the first one.
    """
    name = getattr(model, "name_or_path", None) or getattr(getattr(model, "config", None), "_name_or_path", None)
    override_token = _GENERATION_EOS_OVERRIDE.get(name)
    if override_token is not None:
        return tokenizer.convert_tokens_to_ids(override_token)

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple, set)):
        eos = list(eos)
        if not eos:
            return tokenizer.eos_token_id
        return tokenizer.eos_token_id if tokenizer.eos_token_id in eos else eos[0]
    return eos


def normalize_for_resume_comparison(s: str, model: str) -> str:
    """
    Normalize a prompt string for comparison when determining if generation can be resumed.

    :param s: The prompt string to normalize.
    :param model: The model name.
    :return: The normalized prompt string.
    """
    if model in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
        # gpt-oss uses current date in the prompt, which may differ between runs. We ignore these differences for resume comparison.
        s = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "", s, count=1)

    if model in {"meta-llama/Llama-3.2-3B-Instruct"}:
        # format:
        # '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: <date>\n\n
        s = re.sub(r"Today Date: .+?\n\n", "", s, count=1)

    return s.strip()

def prompt_compare_for_resume(prompt1: str, prompt2: str, model: str) -> bool:
    """
    Compare two prompts to determine if they are equivalent for the purpose of resuming generation.

    :param prompt1: The first prompt string.
    :param prompt2: The second prompt string.
    :param model: The model name.
    :return: True if the prompts are equivalent, False otherwise.
    """
    prompt1 = normalize_for_resume_comparison(prompt1, model)
    prompt2 = normalize_for_resume_comparison(prompt2, model)

    return prompt1.strip() == prompt2.strip()


GEMMA4_HYBRID_ATTENTION_NAME = "gemma4_hybrid_attention"


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand key/value heads by ``n_rep`` to match the number of query heads (GQA)."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _chunked_global_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    softcap: float | None = None,
    q_chunk_size: int = 4096,
    kv_chunk_size: int = 4096,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """
    Chunked online-softmax attention (the flash-attention algorithm, hand-written in
    plain PyTorch, no Triton/torch.compile involved). Used for Gemma 4's global-
    attention layers (head_dim=512), where no FlashAttention kernel applies (hard cap
    at head_dim=256) and PyTorch's flex_attention repeatedly hit Inductor/Triton
    shared-memory bugs on this torch/Python build. Chunking both the query and
    key/value dimensions bounds peak memory independently of document length.

    :param module: the attention module; only ``head_dim`` and ``num_key_value_groups``
        are read from it.
    :param query: shape (batch, num_heads, q_len, head_dim).
    :param key: shape (batch, num_kv_heads, kv_len, head_dim).
    :param value: shape (batch, num_kv_heads, kv_len, v_head_dim).
    :param attention_mask: additive mask broadcastable to
        (batch, 1_or_num_heads, q_len, kv_len), or None -- in which case a causal
        mask is derived from the query/key chunk positions instead. The ``None``
        case is not just a convenience default: transformers' ``create_causal_mask``
        only builds a mask for attention implementations it recognizes and treats
        any unregistered custom name (``gemma4_hybrid_attention`` included) as
        mask-free, like a flash-attention kernel with its own internal causal
        handling (see ``masking_utils._preprocess_mask_arguments``). So in real
        model.generate() calls this function is always given ``attention_mask=None``
        and must enforce causality itself, or these layers silently attend to
        future tokens.
    :param scaling: defaults to ``module.head_dim ** -0.5`` if None.
    :param softcap: attention-logit softcap, applied before the mask (matches
        ``eager_attention_forward``'s convention).
    :param q_chunk_size: query rows processed per outer-loop iteration.
    :param kv_chunk_size: key/value rows processed per inner-loop iteration.
    :return: (attn_output, None) -- shape (batch, q_len, num_heads, v_head_dim),
        matching the ``(output, attn_weights)`` convention of other attention
        interfaces (no weights are returned, matching FA2/flex_attention's contract).
    """
    if scaling is None:
        scaling = module.head_dim**-0.5

    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)

    bsz, num_heads, q_len, _ = query.shape
    kv_len = key_states.shape[2]
    v_head_dim = value_states.shape[-1]
    full_out = query.new_zeros(bsz, num_heads, q_len, v_head_dim, dtype=torch.float32)

    # Queries are always the last q_len positions of the kv sequence (this holds for
    # both prefill, where kv_offset == 0, and incremental decoding, where past kv
    # entries precede the new queries) -- this offset is only used to build the
    # causal mask ourselves below when no mask was supplied.
    kv_offset = kv_len - q_len

    for qs in range(0, q_len, q_chunk_size):
        qe = min(qs + q_chunk_size, q_len)
        q_block = query[:, :, qs:qe, :]
        out = q_block.new_zeros(bsz, num_heads, qe - qs, v_head_dim, dtype=torch.float32)
        running_max = q_block.new_full((bsz, num_heads, qe - qs, 1), float("-inf"), dtype=torch.float32)
        running_sum = q_block.new_zeros((bsz, num_heads, qe - qs, 1), dtype=torch.float32)

        # With no explicit mask we enforce causality ourselves (see the docstring),
        # so kv chunks entirely past the last query position of this block can be
        # skipped outright instead of being computed and then fully masked out.
        kv_stop = kv_len if attention_mask is not None else min(kv_len, qe + kv_offset)

        for ks in range(0, kv_stop, kv_chunk_size):
            ke = min(ks + kv_chunk_size, kv_stop)
            k_chunk = key_states[:, :, ks:ke, :]
            v_chunk = value_states[:, :, ks:ke, :]

            scores = torch.matmul(q_block, k_chunk.transpose(2, 3)) * scaling
            if softcap is not None:
                scores = scores / softcap
                scores = torch.tanh(scores)
                scores = scores * softcap
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, qs:qe, ks:ke]
            scores = scores.float()
            if attention_mask is None:
                q_pos = torch.arange(qs, qe, device=query.device) + kv_offset
                k_pos = torch.arange(ks, ke, device=query.device)
                causal = k_pos[None, :] > q_pos[:, None]
                if causal.any():
                    scores = scores.masked_fill(causal, torch.finfo(torch.float32).min)

            chunk_max = scores.amax(dim=-1, keepdim=True)
            new_max = torch.maximum(running_max, chunk_max)
            correction = torch.exp(running_max - new_max)
            exp_scores = torch.exp(scores - new_max)

            out = out * correction + torch.matmul(exp_scores.to(v_chunk.dtype), v_chunk).float()
            running_sum = running_sum * correction + exp_scores.sum(dim=-1, keepdim=True)
            running_max = new_max

        full_out[:, :, qs:qe, :] = out / running_sum

    attn_output = full_out.to(query.dtype).transpose(1, 2).contiguous()
    return attn_output, None


def _gemma4_hybrid_attention_forward(module, query, key, value, attention_mask, **kwargs):
    """
    Per-layer attention dispatch for Gemma 4: FlashAttention2 for sliding-window
    layers (head_dim=256), chunked online-softmax for global-attention layers
    (head_dim=512). See ``_chunked_global_attention_forward`` and
    ``_register_gemma4_hybrid_attention`` for the full rationale.
    """
    if module.head_dim <= 256:
        from transformers.integrations.flash_attention import flash_attention_forward

        # flash_attention_forward hardcodes attn_implementation=module.config._attn_implementation
        # when picking which FA kernel variant to lazy-import, so it cannot be overridden via
        # kwargs. module.config is the single shared config object for every layer, and this
        # runs single-threaded/eagerly (no torch.compile involved here), so a scoped swap is safe.
        original_impl = module.config._attn_implementation
        module.config._attn_implementation = "flash_attention_2"
        try:
            return flash_attention_forward(module, query, key, value, attention_mask, **kwargs)
        finally:
            module.config._attn_implementation = original_impl
    return _chunked_global_attention_forward(module, query, key, value, attention_mask, **kwargs)


@lru_cache(maxsize=1)
def _register_gemma4_hybrid_attention() -> str:
    """
    Register the Gemma-4-specific attention dispatcher and return its name.

    Gemma 4 interleaves sliding-window layers (head_dim=256) with a few global-
    attention layers (head_dim=512). No FlashAttention kernel (FA2/FA3/FA4) supports
    head_dim > 256. SDPA has no fused backend for 512 either, so it silently falls
    back to the unfused "math" path, which materializes the full seq_len x seq_len
    attention matrix and OOMs on long documents. flex_attention would in principle
    avoid that, but on this torch/Python build its compiled kernels repeatedly
    overflow the GPU's per-block shared memory in different, evolving ways (both the
    plain forward kernel and, separately, the KV-split combine kernel used during
    decoding) -- these are Inductor/Triton default-heuristic bugs, not something
    tunable away from user code with any confidence.

    So: keep FlashAttention2 (fast, no issue at head_dim=256) for the sliding-window
    layers, and use a hand-written, uncompiled, chunked online-softmax attention
    (the flash-attention algorithm implemented directly in PyTorch, no Triton
    involved) for just the global-attention layers. Chunking both the query and
    key/value dimensions bounds peak memory independently of document length, and
    since it never goes through torch.compile it cannot hit the compiler bugs above.
    Verified to match the dense reference attention (with softcap and padding-mask
    edge cases) in tests/test_gemma4_hybrid_attention.py.
    """
    from transformers import AttentionInterface

    AttentionInterface.register(GEMMA4_HYBRID_ATTENTION_NAME, _gemma4_hybrid_attention_forward)
    return GEMMA4_HYBRID_ATTENTION_NAME


@lru_cache(maxsize=1)
def _flash_attention_4_usable() -> bool:
    """
    Whether ``flash_attention_4`` will actually run, not just whether its distribution is
    installed.

    ``transformers.utils.is_flash_attn_4_available`` only checks package metadata
    (``importlib.metadata``'s package-to-distribution mapping) and is a false positive here:
    the installed ``flash-attn==2.8.3.post1`` overwrites 21 files shared with
    ``flash-attn-4``'s ``flash_attn/cute/`` package on disk (both wheels ship a copy; whichever
    installs last wins), and the installed ``nvidia-cutlass-dsl`` build is missing a module
    ``flash_attn/cute/ampere_helpers.py`` imports. In such an environment
    ``is_flash_attn_4_available()`` returns True, but
    ``from flash_attn.cute import flash_attn_func`` raises
    ``ModuleNotFoundError: No module named 'cutlass.utils.ampere_helpers'``. Actually importing
    it is the only reliable check.
    """
    from transformers.utils import is_flash_attn_4_available

    if not is_flash_attn_4_available():
        return False
    try:
        from flash_attn.cute import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401
    except Exception:
        return False
    return True


def select_flash_attention(model: str) -> str:
    """
    Select the appropriate flash attention implementation based on the model.

    :param model: The model name.
    :return: The flash attention implementation to use.
    """
    if model in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
          # gpt-oss masks are built from a varying composition of causal/sliding/padding
          # mask functions, and create_block_mask() specializes on Q_LEN/KV_LEN ints, so
          # each combination is a separate Dynamo graph. The default limit of 8 is used up
          # within a few examples when the forward pass is driven manually (--guidance),
          # after which Dynamo permanently skips the frame and falls back to eager
          # flex_attention -- which materializes the full heads x Q x KV score matrix and
          # OOMs on long prompts. The limit is a one-way door, so raise it before load.
          torch._dynamo.config.recompile_limit = 128
          torch._dynamo.config.accumulated_recompile_limit = 2048
          return "flex_attention"

    if "gemma-4" in model:
        return _register_gemma4_hybrid_attention()

    return "flash_attention_2"


def extractive_speculation_generate_kwargs(model, ext_dec: bool, speculate_limit: int) -> dict:
    """
    The ``generate`` keyword arguments that route generation through transformers' assisted
    decoding, which is how extractive speculation is run.

    The two arguments belong together and must not be set independently:

    ``custom_generate``
        The assisted-decoding loop itself. It has to be named explicitly because there is no
        assistant model here -- the draft tokens come from
        :class:`~extractivelyguidedgeneration.candidate_generator.ExtractiveSpeculation`,
        injected through ``model._get_candidate_generator``.

    ``cache_implementation="dynamic_full"``
        A KV cache built from full-attention layers only. Assisted decoding rolls the cache
        back with ``Cache.crop`` after every rejected draft token, and a
        ``DynamicSlidingWindowLayer`` refuses to be cropped once it has seen more tokens than
        its window ("Cannot ``crop`` a ``DynamicSlidingWindowLayer`` ..."), which here is every
        prompt. transformers sets this by itself for genuine assisted generation (see
        ``_prepare_cache_for_generation``), but it reads the generation mode off
        ``assistant_model`` -- ``None`` in our case -- so it takes us for plain greedy search
        and leaves the sliding layers in place.

        The affected models are the ones whose config has ``sliding_attention`` or
        ``chunked_attention`` in ``layer_types``; of those in use here that is gpt-oss, Olmo 3.1
        and Gemma 4. Gemma 4 escaped it only by accident: its text config carries
        ``num_kv_shared_layers=0``, and ``DynamicCache`` slices ``layer_types[:-0]``, i.e. to
        nothing, so it fell back to plain layers. Do not rely on that.

        The full cache costs memory -- the sliding layers keep every position instead of a
        window -- but not correctness: the window is enforced by the attention mask (and by
        FlashAttention's ``window_size``), never by the cache.

    :param model: The model ``generate`` will be called on.
    :param ext_dec: Whether extractively guided decoding is on.
    :param speculate_limit: Maximum number of speculated tokens; 0 turns speculation off.
    :return: Keyword arguments to splat into ``model.generate``; empty when not speculating.
    """
    from transformers.generation.utils import GENERATION_MODES_MAPPING, GenerationMode

    if not (ext_dec and speculate_limit > 0):
        return {}

    return {
        "custom_generate": getattr(type(model), GENERATION_MODES_MAPPING[GenerationMode.ASSISTED_GENERATION]),
        "cache_implementation": "dynamic_full",
    }


def distribute_token_budget(lengths: Sequence[int], budget: int) -> List[int]:
    """
    Splits a token budget among parts of the given lengths.

    The split is equal, but tokens that a part shorter than its equal share does not need are
    redistributed among the longer parts. Thus, a part is never truncated below the equal share
    and the whole budget is used whenever the parts are long enough to fill it.

    :param lengths: Number of tokens of every part.
    :param budget: Total number of tokens that all parts together may use.
    :return: Per part token budget (in the order of :paramref:`lengths`) that sums up to at most
        :paramref:`budget`.
    """
    res = [0] * len(lengths)
    remaining = budget
    # From the shortest part to the longest one, so that the budget left unused by the short parts
    # is spread among the not yet processed (longer) ones.
    parts_left = len(lengths)
    for i in sorted(range(len(lengths)), key=lambda idx: lengths[idx]):
        res[i] = min(lengths[i], remaining // parts_left)
        remaining -= res[i]
        parts_left -= 1

    return res


class TokenBudgetTruncate:
    """
    Jinja2 ``truncate`` filter that cuts a template part down to a token budget. It allows
    truncation done by parts, as every filter call has its own budget::

        env = jinja2.Environment()
        env.filters["truncate"] = TokenBudgetTruncate({tokenizer.name_or_path: tokenizer})

    In a template:

    .. code-block:: jinja

        {{ txt_target_paper | truncate(tokenizer_name="casperhansen/llama-3.3-70b-instruct-awq",
                                       number_of_tokens=30000, direction="right",
                                       backend="transformers") }}

    A string is truncated on its own. A sequence of strings shares the given budget, which is
    distributed equally among its items (see :func:`distribute_token_budget`), and a sequence of
    truncated strings is returned. That is how e.g. all cited papers can share a single citation
    budget instead of the first one eating it all.

    ``number_of_tokens=None`` disables truncation, so a template with this filter renders exactly
    the same output as a template without it.
    """

    def __init__(self, preloaded_tokenizers: Optional[Mapping[str, Any]] = None):
        """
        :param preloaded_tokenizers: Already instantiated transformers tokenizers, keyed by the
            ``tokenizer_name`` used in a template. Saves loading the very same tokenizer again.
        """
        self._tokenizers = {("transformers", name): tokenizer
                            for name, tokenizer in (preloaded_tokenizers or {}).items()}

    def _tokenizer(self, tokenizer_name: str, backend: str):
        """
        Obtains (and caches) the tokenizer for given backend.

        :param tokenizer_name: Name or path of the tokenizer.
        :param backend: Tokenizer backend. Only "transformers" is supported for now.
        :return: The tokenizer.
        :raise ValueError: On unknown backend.
        """
        if backend != "transformers":
            raise ValueError(f"Unsupported truncate backend {backend!r}, only 'transformers' is supported.")

        key = (backend, tokenizer_name)
        if key not in self._tokenizers:
            from transformers import AutoTokenizer
            self._tokenizers[key] = AutoTokenizer.from_pretrained(tokenizer_name)

        return self._tokenizers[key]

    @staticmethod
    def _cut(tokens: List[int], number_of_tokens: int, direction: str, tokenizer) -> str:
        """
        Cuts already tokenized text down to given number of tokens.

        :param tokens: Token ids of the text.
        :param number_of_tokens: Maximal number of tokens that is kept.
        :param direction: Side that is cut off. "right" keeps the beginning of the text,
            "left" keeps its end.
        :param tokenizer: Tokenizer that produced the ids and that is used for decoding.
        :return: The decoded, truncated text.
        :raise ValueError: On unknown direction.
        """
        if direction == "right":
            tokens = tokens[:number_of_tokens]
        elif direction == "left":
            tokens = tokens[len(tokens) - number_of_tokens:]
        else:
            raise ValueError(f"Unknown truncate direction {direction!r}, use 'right' or 'left'.")

        return tokenizer.decode(tokens, skip_special_tokens=True)

    def __call__(self, value: Union[str, Sequence[str], None], tokenizer_name: str,
                 number_of_tokens: Optional[int] = None, direction: str = "right",
                 backend: str = "transformers") -> Union[str, List[str], None]:
        """
        :param value: Text, or a sequence of texts that share the budget. Non string items are
            passed through untouched.
        :param tokenizer_name: Name or path of the tokenizer used for counting the tokens.
        :param number_of_tokens: The budget. None means no truncation at all.
        :param direction: Side that is cut off. "right" keeps the beginning of the text,
            "left" keeps its end.
        :param backend: Tokenizer backend. Only "transformers" is supported for now.
        :return: Truncated text, or sequence of truncated texts for a sequence input.
        :raise ValueError: On negative budget, unknown direction, or unknown backend.
        """
        if number_of_tokens is None or value is None:
            return value

        if number_of_tokens < 0:
            raise ValueError(f"Truncate budget must not be negative, got {number_of_tokens}.")

        tokenizer = self._tokenizer(tokenizer_name, backend)

        if isinstance(value, str):
            tokens = tokenizer.encode(value, add_special_tokens=False)
            if len(tokens) <= number_of_tokens:
                return value
            return self._cut(tokens, number_of_tokens, direction, tokenizer)

        parts = list(value)
        tokenized = [tokenizer.encode(p, add_special_tokens=False) if isinstance(p, str) else []
                     for p in parts]
        budgets = distribute_token_budget([len(t) for t in tokenized], number_of_tokens)

        return [p if len(t) <= b else self._cut(t, b, direction, tokenizer)
                for p, t, b in zip(parts, tokenized, budgets)]


# Tokens kept free on top of max_new_tokens when a prompt is fitted into the context window.
# Covers the tokens a generation path appends to the prompt by itself (the gpt-oss guidance
# path adds 8 channel tokens), guidance refusing to run once len(tokens) >= the window, and small
# differences between how guidance and the transformers tokenizer tokenize the prompt string.
CONTEXT_RESERVE_TOKENS = 16


def model_context_window(config) -> Optional[int]:
    """
    Maximum number of positions a model supports.

    :param config: Model config. Multimodal configs (e.g. Gemma) keep the value in ``text_config``.
    :return: The context window size, or None when the config does not state it.
    """
    for c in (config, getattr(config, "text_config", None)):
        size = getattr(c, "max_position_embeddings", None) if c is not None else None
        if size:
            return size
    return None


def prompt_token_budget(max_context_len: Optional[int], max_new_tokens: int,
                        reserve: int = CONTEXT_RESERVE_TOKENS) -> Optional[int]:
    """
    Maximal number of prompt tokens that still leaves room for the whole generation.

    :param max_context_len: Context window of the model. None means unlimited.
    :param max_new_tokens: Number of tokens reserved for the generation.
    :param reserve: Additional tokens kept free, see :data:`CONTEXT_RESERVE_TOKENS`.
    :return: The budget, or None when unlimited.
    """
    if max_context_len is None:
        return None
    return max_context_len - max_new_tokens - reserve


def fit_document_to_context(render_prompt: Callable[[str], str], document: str, tokenizer,
                            max_context_len: Optional[int], max_new_tokens: int,
                            reserve: int = CONTEXT_RESERVE_TOKENS) -> Tuple[str, str, int]:
    """
    Cuts the end of a document off so that the prompt it is rendered into fits into the context
    window together with the whole generation. Only the document is truncated, the rest of the
    prompt (instructions, chat template) stays intact.

    When the prompt fits, it is returned untouched, so prompts of examples that fit are the same
    as without this function.

    :param render_prompt: Renders the complete prompt (as passed to the tokenizer) for a document.
    :param document: The document to fit.
    :param tokenizer: Tokenizer used for generation.
    :param max_context_len: Context window of the model. None disables truncation.
    :param max_new_tokens: Number of tokens reserved for the generation.
    :param reserve: Additional tokens kept free, see :data:`CONTEXT_RESERVE_TOKENS`.
    :return: The prompt, the (possibly truncated) document, and the number of removed document tokens.
    :raise ValueError: When the prompt does not fit even with an empty document.
    """
    prompt = render_prompt(document)
    budget = prompt_token_budget(max_context_len, max_new_tokens, reserve)
    if budget is None:
        return prompt, document, 0

    prompt_len = len(tokenizer(prompt)["input_ids"])
    if prompt_len <= budget:
        return prompt, document, 0

    doc_tokens = tokenizer.encode(document, add_special_tokens=False)
    keep = len(doc_tokens)
    # Decoding and rendering may merge tokens differently at the cut, so it is checked again until it fits.
    while prompt_len > budget:
        if keep == 0:
            raise ValueError(f"Prompt does not fit into the budget of {budget} tokens even with an empty document.")
        keep = max(0, keep - (prompt_len - budget))
        document_truncated = tokenizer.decode(doc_tokens[:keep], skip_special_tokens=True)
        prompt = render_prompt(document_truncated)
        prompt_len = len(tokenizer(prompt)["input_ids"])

    return prompt, document_truncated, len(doc_tokens) - keep
