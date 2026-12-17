import sys
import os
import glob
import re

TARGET_VERSION = "0.3.1"

# guidance rolls the KV cache back with crop() whenever the token prefix it has cached
# diverges from the one it needs, which happens on every grammar backtrack and at every
# prompt boundary. transformers builds the default cache from config.layer_types, so a
# model that declares sliding_attention / chunked_attention layers gets
# DynamicSlidingWindowLayers - and those refuse to be cropped once they have seen more
# tokens than their window ("Cannot `crop` a `DynamicSlidingWindowLayer` ..."), which is
# every prompt in these experiments.
#
# A DynamicCache built without a config uses full layers only and crops fine. That costs
# memory (the sliding layers keep every position instead of a window) but not correctness:
# the window is enforced by the attention mask, never by the cache.
#
# Keyed on the config rather than on the model name on purpose. The first version of this
# patch tested for "gpt-oss" and so silently did nothing for Olmo 3.1, which has 48
# sliding layers of its own and lost a whole configuration grid to it.
CACHE_PATCH_CODE = """            # --- FORCE A CROPPABLE KV CACHE FOR SLIDING WINDOW MODELS ---
            # Models whose config declares sliding_attention / chunked_attention
            # layers get DynamicSlidingWindowLayers, which raise on crop() once
            # they have seen more tokens than their window. A DynamicCache built
            # without a config uses full layers only, which crop fine; the window
            # is enforced by the attention mask, not by the cache.
            try:
                from transformers.cache_utils import DynamicCache

                _layer_types = getattr(
                    self.model_obj.config.get_text_config(decoder=True), "layer_types", None
                ) or ()
                if any(t in ("sliding_attention", "chunked_attention") for t in _layer_types):
                    self._past_key_values = DynamicCache()
                    warnings.warn(
                        f"Forcing a full DynamicCache for {self.model}: its sliding window "
                        f"cache layers cannot be cropped.",
                        stacklevel=1,
                    )
            except (ImportError, AttributeError):
                pass
            # ------------------------------------------------------------
"""

CACHE_PATCH_SEARCH = (
    "        past_key_values = self._past_key_values\n"
    "        if past_key_values is None:\n"
    "            past_length = 0\n"
)

# The gpt-oss-only predecessor of CACHE_PATCH_CODE, matched from its opening marker to its
# closing rule. It is stripped before the current patch is applied, so a venv patched by an
# older checkout is upgraded rather than reported as already patched. Matched by pattern and
# not by literal because the block as it landed in site-packages carries trailing whitespace
# that the literal in this file does not.
LEGACY_CACHE_PATCH_PATTERN = re.compile(
    r"[ \t]*# --- FORCE STANDARD CACHE ONLY FOR GPT-OSS ---\n"
    r".*?"
    r"[ \t]*# -+\n",
    re.S,
)

# transformers runs the LM head over every position of the forward pass unless it is told
# otherwise (logits_to_keep defaults to 0, meaning "keep all"), and guidance then upcasts
# the whole tensor to fp32 on the GPU and copies it to host -- only to throw away every row
# but the last, unless include_all_uncached_tokens is set. At gpt-oss-20b's vocab of 201088
# that is seq_len x 201088 x 4 B, i.e. 94 GB for a 117k-token prompt, allocated and copied
# once per prefill. It OOMs a 95 GB card on every long example and is the dominant cost on
# the ones that survive.
#
# Conditioned on include_all_uncached_tokens rather than hardcoded to 1 on purpose: with
# token probabilities enabled the engine really does read the intermediate rows (ff_logits
# in models/_engine/_engine.py), and backtracking / token healing makes new_token_ids many
# tokens long, so those rows are not interchangeable with the last one.
#
# Anchored on the batched call: the per-token fallback below it already feeds one token at
# a time, so it computes a single row either way.
LOGITS_TO_KEEP_SEARCH = (
    "                    attention_mask=torch.ones(1, past_length + len(new_token_ids)).to(self.device),\n"
    "                    return_dict=True,\n"
    "                    output_attentions=False,\n"
    "                    output_hidden_states=False,\n"
    "                )\n"
)

LOGITS_TO_KEEP_REPLACE = (
    "                    attention_mask=torch.ones(1, past_length + len(new_token_ids)).to(self.device),\n"
    "                    return_dict=True,\n"
    "                    output_attentions=False,\n"
    "                    output_hidden_states=False,\n"
    "                    # --- ONLY MATERIALIZE THE LOGITS THAT ARE ACTUALLY READ ---\n"
    "                    # Without this the LM head runs over every position of the prefill and\n"
    "                    # the .float() below allocates seq_len x vocab x 4 B on the GPU (94 GB\n"
    "                    # at a 117k-token prompt on gpt-oss-20b) just to keep a single row.\n"
    "                    logits_to_keep=0 if include_all_uncached_tokens else 1,\n"
    "                    # ----------------------------------------------------------\n"
    "                )\n"
)

# Captures reach the interpreter as raw bytes and are decoded strictly, so a
# single malformed UTF-8 sequence anywhere in a capture aborts the whole run
# with "UnicodeDecodeError: 'utf-8' codec can't decode bytes ...". A byte-level
# grammar (e.g. a permissive /(.|\n)+/ over text with heavy non-ASCII) does not
# constrain the model to valid UTF-8, so this is reachable in practice.
# Replacing the offending bytes keeps the capture - and the run - alive.
CAPTURE_DECODE_SEARCH = (
    '                    for value, log_prob in zip(values, log_probs, strict=True):\n'
    '                        yield self.state.apply_capture(name, value.decode("utf-8"), log_prob=log_prob, is_append=True)\n'
    '                else:\n'
    '                    assert isinstance(log_probs, float)\n'
    '                    yield self.state.apply_capture(name, values.decode("utf-8"), log_prob=log_probs, is_append=False)\n'
)

CAPTURE_DECODE_REPLACE = (
    '                    # --- TOLERATE MALFORMED UTF-8 IN CAPTURES ---\n'
    '                    # Byte-level grammars can accept byte sequences that are not\n'
    '                    # valid UTF-8; decoding them strictly would abort generation.\n'
    '                    for value, log_prob in zip(values, log_probs, strict=True):\n'
    '                        yield self.state.apply_capture(name, value.decode("utf-8", errors="replace"), log_prob=log_prob, is_append=True)\n'
    '                else:\n'
    '                    assert isinstance(log_probs, float)\n'
    '                    yield self.state.apply_capture(name, values.decode("utf-8", errors="replace"), log_prob=log_probs, is_append=False)\n'
    '                    # -------------------------------------------\n'
)

# Generated bytes are decoded incrementally; an incomplete UTF-8 sequence at the end of a
# chunk is held back in delayed_bytes until the rest arrives. When generation stops (e.g.
# at max_tokens) right after a byte-level tokenizer emitted only part of a multi-byte
# character, the leftover bytes make guidance raise
#     "RuntimeError: Shouldn't have any delayed bytes left..."
# and the whole example is lost. Seen on OARelatedWork guidance runs of Qwen2.5-0.5B
# (2 examples) and Llama-3.2-3B (1 example), whose generations frequently hit the
# 4096-token limit. The capture itself is already decoded with errors="replace" (patch
# above), so only the prompt state needs the remainder; it gets the same treatment.
DELAYED_BYTES_SEARCH = (
    '        if delayed_bytes:\n'
    '            raise RuntimeError("Shouldn\'t have any delayed bytes left...")\n'
)

DELAYED_BYTES_REPLACE = (
    '        if delayed_bytes:\n'
    '            # --- TOLERATE TRUNCATION INSIDE A MULTI-BYTE UTF-8 CHARACTER ---\n'
    '            # Generation can stop (e.g. at max_tokens) after only part of a\n'
    '            # multi-byte character was emitted; keep the output instead of\n'
    '            # aborting the whole generation.\n'
    '            self.state.prompt += delayed_bytes.decode("utf-8", errors="replace")\n'
    '            # ----------------------------------------------------------------\n'
)

# guidance constructs the llguidance interpreter without ever passing `limits`, so
# llguidance's parser limits are unreachable from user code even though LLInterpreter
# accepts them. At the default initial_lexer_fuel of 1_000_000 the substring grammar
# (%regex substring_chars over the whole cited-papers document) fails to build for any
# document above roughly 90k characters with
#     "initial lexer configuration (grammar) too big (limit for this grammar: 1000000)"
# which is ~88% of the OARelatedWork test set at gpt-oss-20b's token budget, and the
# failure threshold is identical across models because it depends only on the document.
#
# Measured on the real documents with these values: the largest document in the set
# (512_754 chars / 515 KB) builds in 1.2 s for ~50 MB over baseline, against 1.0 s to
# fail at the default. Construction is cheap; what these values do NOT settle is the
# per-token cost, since step_lexer_fuel / step_max_items apply during mask computation.
#
# Overridable by environment variable so the values can be swept without re-patching;
# the defaults here are the measured ones and are what an unmodified run uses.
LIMITS_SEARCH = (
    "        self.ll_interpreter = llguidance.LLInterpreter(\n"
    "            self.ll_tokenizer,\n"
    "            grammar,\n"
    "            enable_backtrack,\n"
    "            enable_ff_tokens,\n"
    '            log_level=int(os.environ.get("LLGUIDANCE_LOG_LEVEL", "1")),\n'
    "        )\n"
)

LIMITS_REPLACE = (
    "        # --- RAISE LLGUIDANCE PARSER LIMITS ---\n"
    "        # Without this the substring grammar fails to build for documents above\n"
    "        # ~90k characters; guidance offers no way to set these itself.\n"
    "        _limits = llguidance.LLParserLimits(\n"
    '            initial_lexer_fuel=int(os.environ.get("LLGUIDANCE_INITIAL_LEXER_FUEL", 100_000_000)),\n'
    '            step_lexer_fuel=int(os.environ.get("LLGUIDANCE_STEP_LEXER_FUEL", 10_000_000)),\n'
    '            max_lexer_states=int(os.environ.get("LLGUIDANCE_MAX_LEXER_STATES", 2_000_000)),\n'
    '            max_grammar_size=int(os.environ.get("LLGUIDANCE_MAX_GRAMMAR_SIZE", 5_000_000)),\n'
    "        )\n"
    "        self.ll_interpreter = llguidance.LLInterpreter(\n"
    "            self.ll_tokenizer,\n"
    "            grammar,\n"
    "            enable_backtrack,\n"
    "            enable_ff_tokens,\n"
    '            log_level=int(os.environ.get("LLGUIDANCE_LOG_LEVEL", "1")),\n'
    "            limits=_limits,\n"
    "        )\n"
    "        # --------------------------------------\n"
)

# One entry per patch: the file inside the guidance package, a marker that tells
# the patch has already been applied, the text to search for, its replacement, and
# an optional pattern matching a superseded version of the patch that has to be
# removed first.
PATCHES = (
    (
        os.path.join("models", "_transformers.py"),
        "--- FORCE A CROPPABLE KV CACHE FOR SLIDING WINDOW MODELS ---",
        CACHE_PATCH_SEARCH,
        CACHE_PATCH_SEARCH + CACHE_PATCH_CODE,
        LEGACY_CACHE_PATCH_PATTERN,
    ),
    (
        os.path.join("models", "_engine", "_interpreter.py"),
        "--- TOLERATE MALFORMED UTF-8 IN CAPTURES ---",
        CAPTURE_DECODE_SEARCH,
        CAPTURE_DECODE_REPLACE,
        None,
    ),
    (
        os.path.join("models", "_engine", "_interpreter.py"),
        "--- TOLERATE TRUNCATION INSIDE A MULTI-BYTE UTF-8 CHARACTER ---",
        DELAYED_BYTES_SEARCH,
        DELAYED_BYTES_REPLACE,
        None,
    ),
    (
        os.path.join("models", "_transformers.py"),
        "--- ONLY MATERIALIZE THE LOGITS THAT ARE ACTUALLY READ ---",
        LOGITS_TO_KEEP_SEARCH,
        LOGITS_TO_KEEP_REPLACE,
        None,
    ),
    (
        os.path.join("_parser.py"),
        "--- RAISE LLGUIDANCE PARSER LIMITS ---",
        LIMITS_SEARCH,
        LIMITS_REPLACE,
        None,
    ),
)


def apply_patch(guidance_dir, rel_path, marker, search_str, replacement_str, legacy_pattern=None):
    """Apply a single patch. Returns True when the patch is in place afterwards."""
    target_file = os.path.join(guidance_dir, rel_path)
    if not os.path.exists(target_file):
        print(f"Error: Target file {target_file} not found.")
        return False

    with open(target_file, 'r') as f:
        content = f.read()

    if marker in content:
        print(f"Patch already applied to {target_file}. Nothing to do.")
        return True

    # A superseded version of this patch is still in place: take it out, so that the
    # search string below is found again and the current version can replace it.
    if legacy_pattern is not None:
        content, removed = legacy_pattern.subn("", content)
        if removed:
            print(f"Removed {removed} superseded patch block(s) from {target_file}.")

    if search_str not in content:
        print(f"Error: Could not find the target code block to patch in {rel_path}.")
        return False

    with open(target_file, 'w') as f:
        f.write(content.replace(search_str, replacement_str))

    print(f"Successfully applied patch to {target_file}")
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: python patch_guidance.py <path_to_venv>")
        sys.exit(1)

    venv_path = sys.argv[1]

    # Find the guidance package in site-packages
    search_pattern = os.path.join(venv_path, "lib", "python3.*", "site-packages", "guidance")
    guidance_dirs = glob.glob(search_pattern)

    if not guidance_dirs:
        # Also check lib64 just in case
        search_pattern_64 = os.path.join(venv_path, "lib64", "python3.*", "site-packages", "guidance")
        guidance_dirs = glob.glob(search_pattern_64)

    if not guidance_dirs:
        print(f"Error: Could not find 'guidance' package in {venv_path}")
        sys.exit(1)

    guidance_dir = guidance_dirs[0]

    # Check version
    init_file = os.path.join(guidance_dir, "__init__.py")
    if not os.path.exists(init_file):
        print(f"Error: {init_file} does not exist.")
        sys.exit(1)

    with open(init_file, 'r') as f:
        init_content = f.read()

    version_match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', init_content)
    if not version_match:
        print("Warning: Could not determine guidance version from __init__.py")
    else:
        version = version_match.group(1)
        if version != TARGET_VERSION:
            print(f"Error: This patch is intended for guidance version {TARGET_VERSION}. Found version {version}. Aborting.")
            sys.exit(1)

    failed = False
    for rel_path, marker, search_str, replacement_str, legacy_pattern in PATCHES:
        if not apply_patch(guidance_dir, rel_path, marker, search_str, replacement_str, legacy_pattern):
            failed = True

    if failed:
        sys.exit(1)

if __name__ == "__main__":
    main()
