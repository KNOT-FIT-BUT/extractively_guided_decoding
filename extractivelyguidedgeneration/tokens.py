import re
from typing import Sequence

import tokenizers
from transformers import PreTrainedTokenizerBase

# SentencePiece metaspace marker ("lower one eighth block") used to represent a space.
SPIECE_UNDERLINE = "▁"
# SentencePiece byte-fallback tokens, e.g. "<0x0A>" -> raw byte 0x0A.
_BYTE_FALLBACK_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def detect_unicode_normalization(normalizer: tokenizers.normalizers.Normalizer) -> str:
    """
    Detects the type of Unicode normalization applied by a given normalizer.

    :param normalizer: An instance of tokenizers.normalizers.Normalizer.
    :return: A string indicating the type of normalization ("NFKC", "NFD", "NFC", "NFKD", or "None").
    """
    if isinstance(normalizer, tokenizers.normalizers.Sequence):
        for sub_normalizer in normalizer.normalizers:
            # Recursively check each sub-normalizer, not sure whether we can expect multiple sequence normalizers
            return detect_unicode_normalization(sub_normalizer)
    else:
        if isinstance(normalizer, tokenizers.normalizers.NFKC):
            return "NFKC"
        elif isinstance(normalizer, tokenizers.normalizers.NFD):
            return "NFD"
        elif isinstance(normalizer, tokenizers.normalizers.NFC):
            return "NFC"
        elif isinstance(normalizer, tokenizers.normalizers.NFKD):
            return "NFKD"
    return "None"


def vocab_token_to_bytes(tokenizer: PreTrainedTokenizerBase, token_id: int | Sequence[int], unicode_to_byte_map: dict[int, int], casefold: bool = False) -> bytes | list[bytes]:
    """
    Converts token IDs back to their original byte representations using the provided unicode to byte mapping.

    :param tokenizer: The tokenizer used to convert token IDs to tokens.
    :param token_id: A single token ID or a sequence of token IDs to convert.
    :param unicode_to_byte_map: A mapping from Unicode code points to their original byte values.
    :param casefold: Whether to casefold the token strings before conversion. Only proper characters are affected.
    :return: The original byte representation(s) of the token(s).
    """
    single_int = False
    if isinstance(token_id, int):
        token_id = [token_id]
        single_int = True

    # 1. Get the internal vocabulary string
    vocab_str = tokenizer.convert_ids_to_tokens(token_id)

    # Byte-level BPE tokenizers (GPT-2, Llama 3, Qwen, ...) encode every byte as one of
    # 256 mapped unicode characters, so the unicode_to_byte_map covers the whole vocab.
    # SentencePiece tokenizers (Gemma, Llama 2, T5, ...) instead keep literal characters,
    # mark spaces with SPIECE_UNDERLINE and represent raw bytes via "<0xXX>" fallback
    # tokens. The two families need different byte reconstruction.
    #
    # Detection relies on two facts that together make false positives/negatives
    # practically impossible for the models we use:
    #
    #  1. SPIECE_UNDERLINE (U+2581) CANNOT appear in a byte-level BPE token string.
    #     bytes_to_unicode() maps every one of the 256 bytes to a codepoint in the
    #     ranges 33-126, 161-172, 174-255, or 256-323 (see utils.bytes_to_unicode);
    #     the largest possible codepoint is U+0143 (323). A byte-level vocab string
    #     is, by construction, only characters drawn from that alphabet, so a literal
    #     U+2581 (9601) can never occur. Text that actually contains "▁" is stored as
    #     its 3 UTF-8 bytes (0xE2 0x96 0x81), each remapped into the 0-323 alphabet,
    #     never as the literal character. Hence "▁ in any token" => not byte-level.
    #  2. Metaspace SentencePiece models bake SPIECE_UNDERLINE into the trained vocab
    #     (it prefixes essentially every word-initial token) and also reserve the 256
    #     "<0xXX>" byte-fallback tokens. Requiring "<0x00>" as well rejects the only
    #     theoretical false positive: a byte-level model given a hand-authored special
    #     token that happens to contain U+2581.
    vocab = tokenizer.get_vocab()
    is_sentencepiece = "<0x00>" in vocab and any(SPIECE_UNDERLINE in t for t in vocab)

    res = []
    for vs in vocab_str:
        if vs is None:
            # Defensive: ids without a vocab string contribute no bytes.
            res.append(b"")
            continue

        if is_sentencepiece:
            byte_fallback = _BYTE_FALLBACK_RE.fullmatch(vs)
            if byte_fallback is not None:
                # A single raw byte (possibly a partial multi-byte char); keep it exact.
                token_bytes = bytes([int(byte_fallback.group(1), 16)])
            else:
                token_bytes = vs.replace(SPIECE_UNDERLINE, " ").encode("utf-8")
        else:
            # 2. Map every character back to its original byte
            # If a char isn't in the map, it's likely a standard char (ord(c))
            token_bytes = bytes(
                unicode_to_byte_map.get(c, ord(c)) for c in vs
            )

        # --- Apply Casefolding (if requested) ---
        if casefold:
            try:
                decoded_str = token_bytes.decode("utf-8")
                token_bytes = decoded_str.casefold().encode("utf-8")
            except UnicodeDecodeError:
                # The token represents partial bytes (e.g., part of a multi-byte char)
                # We cannot casefold raw binary data. Keep it as is.
                pass

        res.append(token_bytes)

    if single_int:
        return res[0]
    return res


def safe_encode_decode(tokens: list[int], tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """
    Safely round-trips (decode -> encode) a sequence of tokens that may
    have partial UTF-8 bytes at the start or end.

    :param tokens: The list of token IDs to process.
    :param tokenizer: The tokenizer to use for decoding and encoding.
    :return: A new list of token IDs that have been safely round-tripped.
    """

    if not tokens:
        return []

    # 1. Identify partial tokens at the END
    # We backtrack up to 4 tokens (max UTF-8 char length) to find a valid boundary.
    valid_end_index = len(tokens)
    suffix_tokens = []

    for i in range(min(len(tokens), 5)):
        # Try decoding the current candidate sequence
        candidate = tokens[:len(tokens) - i]
        if not candidate:
            break

        decoded = tokenizer.decode(candidate, skip_special_tokens=False)

        # If the decoded string ends with the replacement char (),
        # it implies the last token(s) were incomplete.
        # (Note: This assumes the input text didn't naturally end with )
        if decoded.endswith("\ufffd"):
            # This cut was bad, try peeling off one more token
            valid_end_index = len(tokens) - (i + 1)
            suffix_tokens = tokens[valid_end_index:]
        else:
            # Found a valid end!
            break

    # 2. Identify partial tokens at the START
    # (Only necessary if 'g' is a slice from the middle of a stream)
    valid_start_index = 0
    prefix_tokens = []

    # We only check the valid segment identified in step 1
    middle_candidates = tokens[:valid_end_index]

    for i in range(min(len(middle_candidates), 5)):
        candidate = middle_candidates[i:]
        if not candidate:
            break

        decoded = tokenizer.decode(candidate, skip_special_tokens=False)

        if decoded.startswith("\ufffd"):
            valid_start_index = i + 1
            prefix_tokens = tokens[:valid_start_index]
        else:
            break

    # 3. Separate the valid middle
    valid_middle_tokens = tokens[valid_start_index:valid_end_index]

    # 4. Perform the round-trip ONLY on the valid middle
    if valid_middle_tokens:
        decoded_text = tokenizer.decode(valid_middle_tokens, skip_special_tokens=False)
        # Re-encode to canonicalize (normalization, merging, etc.)
        new_middle_tokens = tokenizer.encode(decoded_text, add_special_tokens=False)
    else:
        new_middle_tokens = []

    # 5. Reconstruct the sequence
    return prefix_tokens + new_middle_tokens + suffix_tokens
