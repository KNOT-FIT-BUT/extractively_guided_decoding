import logging

import torch
from openai_harmony import HarmonyError, load_harmony_encoding, HarmonyEncodingName, Role
from transformers import PreTrainedTokenizerBase

from extractivelyguidedgeneration.utils import OLMO3_THINKING_MODELS


class OutputProcessor:
    """
    Process the output tensor from the model, decoding it into text and extracting relevant parts based on special tokens.
    """
    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer
        self.harmony_enc, self.start_think_token, self.end_think_token = None, None, None
        # Whether the reasoning cleanup should follow Gemma 4 conventions (a literal
        # "thought\n" prefix after the opening token) instead of Qwen's "\n" framing.
        self.gemma_reasoning = False

        self.harmony_message_end_tokens = frozenset()

        if self.tokenizer.name_or_path in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
            self.harmony_enc = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
            # Every harmony message is terminated by one of these; they mark the
            # positions a truncated completion can be safely cut back to
            # (see _parse_harmony).
            self.harmony_message_end_tokens = frozenset(
                self.harmony_enc.encode(t, allowed_special="all")[0] for t in ("<|end|>", "<|return|>")
            )
        elif (self.tokenizer.name_or_path in {"Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"}
              or self.tokenizer.name_or_path in OLMO3_THINKING_MODELS):
            # Olmo 3 Think uses the same <think>...</think> framing as Qwen 3, so the
            # Qwen cleanup (a "\n" framing rather than Gemma's "thought\n" prefix)
            # applies unchanged.
            self.start_think_token = self.tokenizer.convert_tokens_to_ids("<think>")
            self.end_think_token = self.tokenizer.convert_tokens_to_ids("</think>")
        elif self.tokenizer.name_or_path in {"google/gemma-4-31B-it", "QuantTrio/gemma-4-31B-it-AWQ", "google/gemma-4-31B-it-qat-q4_0-unquantized"}:
            # Gemma 4 wraps reasoning in an explicit channel block, generated as
            # "<|channel>thought\n" + reasoning + "\n<channel|>" followed by the
            # final response (see the model's chat template). When reasoning is
            # disabled an empty block is prefilled into the prompt instead, so the
            # generated continuation simply contains no channel tokens and is all
            # response. trigger.get_default_trigger gates guidance on <channel|>.
            self.start_think_token = self.tokenizer.convert_tokens_to_ids("<|channel>")
            self.end_think_token = self.tokenizer.convert_tokens_to_ids("<channel|>")
            self.gemma_reasoning = True
        else:
            logging.info(f"Thinking / reasoning extraction is not supported for this tokenizer ('{self.tokenizer.name_or_path}').")

    def _parse_harmony(self, tokens: list[int]) -> list:
        """
        Parse a gpt-oss completion into harmony messages, tolerating a generation
        that was cut short.

        Truncation (typically by ``max_new_tokens``) inside a message body is
        handled by harmony itself, but a cut inside the header that opens the
        next message - e.g. ``...<|end|><|start|>assistant<|channel|>fin`` - is a
        hard parse error ("Unexpected EOS while waiting for message header to
        complete") that would otherwise abort the whole run. Such a dangling
        header carries no content of its own, because the cut is always before
        its ``<|message|>``, so nothing is lost by cutting the completion back to
        the last message that was actually terminated.

        :param tokens: The generated (completion) tokens, without the prompt.
        :return: The parsed messages; empty when not even the first message was
            completed.
        """
        try:
            return self.harmony_enc.parse_messages_from_completion_tokens(tokens, role=Role.ASSISTANT)
        except HarmonyError:
            pass

        # Walk the message terminators back-to-front and keep the longest prefix
        # that parses. Usually the very first candidate is the answer; the loop
        # matters when a terminator ends up inside the incomplete header itself.
        for cut in (i for i in range(len(tokens) - 1, -1, -1) if tokens[i] in self.harmony_message_end_tokens):
            try:
                parsed = self.harmony_enc.parse_messages_from_completion_tokens(tokens[:cut + 1], role=Role.ASSISTANT)
            except HarmonyError:
                continue
            logging.warning("Generation was cut short mid-message; dropped the trailing incomplete "
                            "harmony message (%d of %d tokens).", len(tokens) - cut - 1, len(tokens))
            return parsed

        logging.warning("Generation was cut short before the first harmony message was completed; "
                        "no output could be parsed.")
        return []

    def __call__(self, output: torch.Tensor) -> tuple[str, str, str]:
        """
        Process the output tensor.

        :param output: The output tensor from the model, expected to have shape (1, seq_len).
        :return: A tuple containing:
            - decoded_texts_special: Decoded texts with special tokens
            - response_texts: Decoded texts without thinking
            - thinking: Decoded texts of the thinking part (between <THINKING> and </THINKING>)
        """

        decoded_texts = self.tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        decoded_texts_special = self.tokenizer.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        if output.dim() > 1:
            decoded_texts = decoded_texts[0]
            decoded_texts_special = decoded_texts_special[0]
            output = output[0]

        response_texts, thinking = None, None
        if self.harmony_enc is not None:
            parsed = self._parse_harmony(output.tolist())
            for message in parsed:
                if message.channel == "final":
                    response_texts = "".join(c.text for c in message.content)
                elif message.channel == "analysis":
                    thinking = "".join(c.text for c in message.content)

                if response_texts is not None and thinking is not None:
                    break

            # Generation may end (e.g. max_new_tokens) before the final channel
            # is emitted; downstream code expects a string, not None.
            if response_texts is None:
                response_texts = ""
        elif self.end_think_token is not None:
            # simple heuristic based on the reasoning start/end tokens
            output_list = output.tolist()

            response_tokens = []
            thinking_tokens = []
            # Both supported families (Qwen, Gemma 4) open reasoning with an explicit
            # token, so we start outside the reasoning block. When reasoning is
            # disabled the opening token is simply absent and everything is response.
            in_thinking = False

            for token_id in output_list:
                if token_id == self.start_think_token:
                    in_thinking = True
                elif token_id == self.end_think_token:
                    in_thinking = False
                else:
                    if in_thinking:
                        thinking_tokens.append(token_id)
                    else:
                        response_tokens.append(token_id)

            response_texts = self.tokenizer.decode(response_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            thinking = self.tokenizer.decode(thinking_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

            if self.gemma_reasoning:
                # Gemma 4 generates a literal "thought\n" right after <|channel>;
                # the response follows "\n<channel|>". Drop that framing.
                response_texts = response_texts.strip()
                thinking = thinking.strip().removeprefix("thought").strip()
            else:
                # Qwen emits "\n\n" after </think> and wraps the reasoning in "\n".
                response_texts = response_texts.removeprefix("\n\n")
                thinking = thinking.removeprefix("\n").removesuffix("\n")

        else:
            response_texts = decoded_texts

        return decoded_texts_special, response_texts, thinking

