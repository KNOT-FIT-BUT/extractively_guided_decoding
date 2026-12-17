from typing import Callable, Optional

import torch
from transformers import PreTrainedTokenizerBase
from transformers.generation.candidate_generator import CandidateGenerator

from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager
from extractivelyguidedgeneration.tokens import safe_encode_decode


class ExtractiveSpeculation(CandidateGenerator):
    """
    Candidate generator that uses an extractive guidance to speculate tokens.
    """

    def __init__(self, decoding_state: DecodingState, a: ExtractiveGuidanceAutomatonManager, trigger: Callable[[torch.Tensor], bool] | None = None, max_speculative_tokens: int = 10,
                 align_with_tokenizer: PreTrainedTokenizerBase | None = None):
        """
        Initialize the processor.

        :param decoding_state: Current decoding state.
        :param a: automaton defining allowed sequences.
        :param trigger: Optional function that takes input_ids and returns True if
                        extractive guidance should be applied.
        :param max_speculative_tokens: Maximum number of speculative tokens to generate.
        :param align_with_tokenizer: Optional tokenizer to align the suffix automaton with.
            By default, it will select the longest tokens fitting in the direct continuation.
            If a tokenizer is provided, it will try to align the tokens with the tokenizer's tokenization.
        """

        self.state = decoding_state
        self.a = a
        self.trigger = (lambda x: True) if trigger is None else trigger
        self.max_speculative_tokens = max_speculative_tokens
        self.align_with_tokenizer = align_with_tokenizer
        # transformers >=5.5 calls get_candidates(input_ids) without
        # is_first_iteration, so we track the first call ourselves. A fresh
        # instance is created per generate() call, so this resets each time.
        self._first_call = True

    def get_speculative_tokens(self, next_state: int) -> list[int]:
        """
        Get speculative tokens based on the suffix automaton and the current input.

        :param next_state: The next state in the suffix automaton after processing the current input.
        """
        if self.a.token_converted:
            greedy_tokens = self.a.get_longest_direct_continuation_token_level(next_state, self.max_speculative_tokens)
        else:
            greedy_tokens = self.a.get_longest_direct_continuation(next_state)
            greedy_tokens = greedy_tokens[:self.max_speculative_tokens]


        if self.align_with_tokenizer is None:
            return greedy_tokens

        # we need to align with the tokenizer
        speculative = safe_encode_decode(greedy_tokens, self.align_with_tokenizer)

        return speculative

    def get_candidates(self, input_ids: torch.LongTensor, is_first_iteration: bool | None = None) -> tuple[torch.LongTensor, Optional[torch.FloatTensor]]:
        """
        Get candidate tokens based on the extractive guidance.

        :param input_ids: The input token IDs generated so far.
        :param is_first_iteration: Whether this is the first iteration of generation.
            Older transformers (<5.0) pass this explicitly; transformers >=5.5
            calls get_candidates(input_ids) without it, in which case it is
            derived from the internal first-call flag.
        :return: Candidate token IDs.
        """
        if is_first_iteration is None:
            is_first_iteration = self._first_call
        self._first_call = False

        self.state.speculating = False
        if not self.trigger(input_ids):
            return input_ids, None

        if is_first_iteration:
            next_state = self.state.automaton_state
        else:
            # we need to lookahead
            next_state = self.a.step(self.state.automaton_state, input_ids[0, -1].item())
            if next_state is None:
                return input_ids, None

        speculative = self.get_speculative_tokens(next_state)

        if not speculative:
            return input_ids, None

        # we are speculating now

        speculative_tensor = torch.tensor(speculative, device=input_ids.device, dtype=input_ids.dtype).unsqueeze(0)

        self.state.automaton_state = next_state
        self.state.speculating = True
        self.state.speculative_confirmed_length = 0
        self.state.speculating_truncated = False
        self.state.speculative_tokens = speculative_tensor

        return torch.cat([input_ids, speculative_tensor], dim=1), None

    def update_candidate_strategy(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, num_matches: int):
        return
