import unittest

import torch

from extractivelyguidedgeneration.candidate_generator import ExtractiveSpeculation
from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager


class TestExtractiveSpeculation(unittest.TestCase):

    def setUp(self):
        self.prefix_tree = PrefixTree([
            (b"A", 20),
            (b"B", 30),
            (b"C", 40),
            (b"D", 50),
        ])

        self.sa = SuffixAutomaton(b"ABCD")
        self.sa.token_conversion(
            self.prefix_tree,
            track_direct=True
        )
        self.a = ExtractiveGuidanceAutomatonManager(self.sa)
        self.state = DecodingState(
            automaton_state={self.a.start_state},
        )
        self.candidate_generator = ExtractiveSpeculation(
            decoding_state=self.state,
            a=self.a,
            trigger=lambda x: torch.any(x == 10).item(),
            max_speculative_tokens=5
        )

    def test_no_trigger(self):
        input_ids = torch.tensor([[1, 2, 3]])

        new_input_ids, _ = self.candidate_generator.get_candidates(input_ids, False)

        self.assertTrue(torch.equal(new_input_ids, input_ids))
        self.assertFalse(self.state.speculating)

    def test_with_trigger_no_speculation(self):
        input_ids = torch.tensor([[1, 2, 10]])

        new_input_ids, _ = self.candidate_generator.get_candidates(input_ids, False)

        self.assertTrue(torch.equal(new_input_ids, input_ids))
        self.assertFalse(self.state.speculating)

    def test_with_trigger_with_speculation(self):
        input_ids = torch.tensor([[1, 2, 10, 20]])
        # we can't move to state after 20, as it expects that it will be moved by the candidate generator

        new_input_ids, _ = self.candidate_generator.get_candidates(input_ids, False)
        expected_speculative = torch.tensor([[30, 40, 50]], dtype=input_ids.dtype)
        self.assertTrue(torch.equal(new_input_ids, torch.cat([input_ids, expected_speculative], dim=1)))
        self.assertTrue(self.state.speculating)
        self.assertTrue(torch.equal(self.state.speculative_tokens, expected_speculative))

    def test_with_trigger_with_speculative_limit_length(self):
        input_ids = torch.tensor([[1, 2, 10, 20]])
        # we can't move to state after 20, as it expects that it will be moved by the candidate generator
        self.candidate_generator.max_speculative_tokens = 2

        new_input_ids, _ = self.candidate_generator.get_candidates(input_ids, False)
        expected_speculative = torch.tensor([[30, 40]], dtype=input_ids.dtype)
        self.assertTrue(torch.equal(new_input_ids, torch.cat([input_ids, expected_speculative], dim=1)))
        self.assertTrue(self.state.speculating)
        self.assertTrue(torch.equal(self.state.speculative_tokens, expected_speculative))
