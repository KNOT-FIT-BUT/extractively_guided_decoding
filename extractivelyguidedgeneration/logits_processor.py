import math
from typing import Callable

import torch
from transformers import LogitsProcessor

from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.suffix_automaton import ExtractiveGuidanceAutomatonManager


class ExtractivelyGuidedLogitsProcessor(LogitsProcessor):
    """
    Logits processor that constrains generation to follow an extractive sequence
    defined by a Suffix Automaton.
    """

    def __init__(self, decoding_state: DecodingState, a: ExtractiveGuidanceAutomatonManager, trigger: Callable[[torch.Tensor], bool] | None = None,
                 allways_allow: torch.Tensor | None = None):
        """
        Initialize the processor.

        :param decoding_state: Current decoding state.
        :param a: Automaton defining allowed sequences.
        :param trigger: Optional function that takes input_ids and returns True if
                        extractive guidance should be applied.
        :param allways_allow: Optional tensor of token IDs that should always be allowed (not masked out).
        """
        self.a = a
        self.state = decoding_state
        self.initialized = False
        self.trigger = (lambda x: True) if trigger is None else trigger
        self.allways_allow = allways_allow
        self.proposed_speculative_tokens_cnt = 0
        self.accepted_speculative_tokens_cnt = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        Apply the extractive guidance to the logits.

        :param input_ids: The input token IDs generated so far.
        :param scores: The logits scores for the next token
            During speculative decoding this is called one token at a time
        :return: Modified scores with constraints applied.
        """

        if self.state.speculating:
            # the generation mixin in assisted_decoding iterates in following way:
            """GenerationMixin._assisted_decoding
            next_token_logits = new_logits.clone()
            if len(logits_processor) > 0:
                for i in range(candidate_length + 1):
                    new_logits[:, i, :] = logits_processor(candidate_input_ids[:, : cur_len + i], new_logits[:, i, :])

            """
            # So during speculation, we get called once per token to be generated

            if self.state.speculating_truncated:
                # previous token was forced to be the end token, we just pass through
                return scores

            if self.state.speculative_confirmed_length == 0:
                # first call of this speculation round, count all proposed speculative tokens
                self.proposed_speculative_tokens_cnt += self.state.speculative_tokens.size(1)

            mask = torch.ones_like(scores, dtype=torch.bool)

            speculative_token = self.state.speculative_tokens[0, self.state.speculative_confirmed_length]

            mask_next = self.a.next_tokens_mask(self.state.automaton_state, scores.size(1), scores.device)

            allowed_scores = scores
            if mask_next is not None:
                if self.allways_allow is not None:
                    mask_next[:, self.allways_allow] = False

                allowed_scores = scores.masked_fill(mask_next, float('-inf'))

            max_allowed_token = torch.argmax(allowed_scores, dim=-1)

            if speculative_token != max_allowed_token:
                self.state.speculating_truncated = True
                return allowed_scores
            else:
                # confirm the speculative token
                mask[0, speculative_token] = False
                self.state.speculative_confirmed_length += 1
                self.accepted_speculative_tokens_cnt += 1
                self.state.automaton_state = self.a.step(self.state.automaton_state, speculative_token.item())

                if self.state.speculative_confirmed_length >= self.state.speculative_tokens.size(1):
                    # finished all speculative tokens
                    self.state.speculating = False
                    self.state.just_switched_off_speculation = True

        else:
            is_extractive = self.trigger(input_ids)

            if not is_extractive:
                self.reset()
                return scores

            if self.initialized:
                if self.state.just_switched_off_speculation:
                    # no need to advance the state, we are already at the correct position
                    self.state.just_switched_off_speculation = False
                else:
                    # Advance the state based on the last generated token
                    token = input_ids[0, -1].item()
                    self.state.automaton_state = self.a.step(self.state.automaton_state, token)
            else:
                self.initialized = True

            mask = self.a.next_tokens_mask(self.state.automaton_state, scores.size(1), scores.device)

            if mask is None:
                # no masking
                return scores

        if self.allways_allow is not None:
            mask[:, self.allways_allow] = False

        scores = scores.masked_fill(mask, float('-inf'))

        return scores

    def reset(self):
        """
        Reset the internal state of the processor.
        """
        self.state.automaton_state = {self.a.start_state}
        self.state.speculating = False
        self.state.speculating_truncated = False
        self.state.speculative_tokens = None
        self.state.speculative_confirmed_length = 0
        self.initialized = False


class ExtractiveSteeringLogitsProcessor(LogitsProcessor):
    """
    Logits processor for extractive steering.
    """

    def __init__(self, decoding_state: DecodingState, a: ExtractiveGuidanceAutomatonManager,
                 allways_allow: torch.Tensor | None = None, target_mass: float = 0.0):
        """
        Initialize the processor.

        :param decoding_state: Current decoding state.
        :param a: Automaton defining allowed sequences.
        :param allways_allow: Optional tensor of token IDs that should always be allowed (not masked out).
        :param target_mass: Minimum desired probability mass for extractive tokens (0.0 to 1.0). If > 0, the processor will bias logits to ensure that valid tokens contain at least this probability mass.
        """
        self.a = a
        self.state = decoding_state
        self.initialized = False
        self.allways_allow = allways_allow
        assert 0.0 <= target_mass <= 1.0, "target_mass must be between 0 and 1"
        self.target_mass = target_mass
        self.target_log_odds = torch.tensor(math.log(self.target_mass / (1.0 - self.target_mass)))

    def redistribute_mass(self, logits: torch.Tensor, ext_mask: torch.Tensor) -> torch.Tensor:
        """
        Ensures minimal probability mas of extractive tokens.

        :param logits: The logits scores for the next token.
        :param ext_mask: A boolean mask indicating which tokens are valid extractive tokens.
        :return: Modified logits with constraints applied.
        """

        # we are implementing the steering by adding scores to the extractive tokens
        # Let's say we have proportion of S_ext / S_others
        # we add b to logits, which means that effectively we do:
        # exp(b) * S_ext / S_others
        # Our target is (x is min prob mass):
        # x / (1 - x)
        # Thus:
        # x / (1 - x) = exp(b) * S_ext / S_others
        # log(x / (1 - x)) = b + log(S_ext / S_others)
        # b = log(x / (1 - x)) - log(S_ext / S_others)

        # We can calculate S efficiently using LogSumExp trick:
        # log(S_ext / S_others) = log(S_ext) - log(S_others) = log(sum(exp(logits_ext))) - log(sum(exp(logits_others))) # normalizers cancel out

        # 1. Create additive masks for LogSumExp
        # 0.0 keeps the logit unchanged, -inf drops it from the LSE calculation
        m_valid = torch.where(ext_mask, 0.0, float('-inf'))
        m_invalid = torch.where(ext_mask, float('-inf'), 0.0)

        # 2. Calculate current log-odds on the GPU
        # dim=-1 ensures compatibility with both 1D and batched 2D logits
        lse_valid = torch.logsumexp(logits + m_valid, dim=-1)
        lse_invalid = torch.logsumexp(logits + m_invalid, dim=-1)

        current_log_odds = lse_valid - lse_invalid

        # 3. Calculate required bias
        # F.relu efficiently executes max(0, T - C)
        # If current_log_odds >= T, relu returns 0.0 and no bias is applied.
        bias = torch.nn.functional.relu(self.target_log_odds - current_log_odds)

        # 5. Reshape bias for broadcasting (if batched) and apply it to valid tokens
        if logits.dim() > 1:
            bias = bias.unsqueeze(-1)

        steered_logits = logits + (bias * ext_mask.to(logits.dtype))

        return steered_logits

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        Apply the steering to the logits.

        :param input_ids: The input token IDs generated so far.
        :param scores: The logits scores for the next token
        :return: Steered scores
        """

        if self.initialized:
            # Advance the state based on the last generated token
            token = input_ids[0, -1].item()
            next_state = self.a.step(self.state.automaton_state, token)

            if next_state is None:
                self.reset()
                self.initialized = True  # prefill phase was done already
            else:
                self.state.automaton_state = next_state
        else:
            self.initialized = True

        mask = self.a.next_tokens_mask(self.state.automaton_state, scores.size(1), scores.device)

        if mask is None:
            # no masking
            return scores

        if self.allways_allow is not None:
            mask[:, self.allways_allow] = False

        scores = self.redistribute_mass(scores, ~mask)  # valid tokens are those not masked

        return scores

    def reset(self):
        """
        Reset the internal state of the processor.
        """
        self.state.automaton_state = {self.a.start_state}
        self.state.speculating = False
        self.state.speculating_truncated = False
        self.state.speculative_tokens = None
        self.state.speculative_confirmed_length = 0
        self.initialized = False
