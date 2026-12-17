import unittest

import torch

from extractivelyguidedgeneration.decoding_state import DecodingState
from extractivelyguidedgeneration.logits_processor import ExtractivelyGuidedLogitsProcessor, ExtractiveSteeringLogitsProcessor
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, ExtractiveGuidanceAutomatonManager


class TestExtractivelyGuidedLogitsProcessor(unittest.TestCase):
    def setUp(self):
        self.sa = SuffixAutomaton([20, 30, 40, 50])
        self.a = ExtractiveGuidanceAutomatonManager(self.sa)

        self.decoding_state = DecodingState(
            automaton_state={self.a.start_state},
            speculating=False
        )

        self.processor = ExtractivelyGuidedLogitsProcessor(
            decoding_state=self.decoding_state,
            a=self.a,
            trigger=lambda x: torch.any(x == 10).item(),
        )

    def test_no_trigger(self):
        input_ids = torch.tensor([[1, 2, 3]])
        scores = torch.randn(1, 100)

        modified_scores = self.processor(input_ids, scores)

        self.assertTrue(torch.equal(modified_scores, scores))

        self.assertFalse(self.processor.initialized)

        self.assertEqual({self.a.start_state}, self.decoding_state.automaton_state)
        self.assertFalse(self.decoding_state.speculating)
        self.assertFalse(self.decoding_state.speculating_truncated)
        self.assertIsNone(self.decoding_state.speculative_tokens)
        self.assertEqual(0, self.decoding_state.speculative_confirmed_length)

    def test_trigger(self):
        input_ids = torch.tensor([[1, 2]])
        scores = torch.randn(1, 100)
        modified_scores = self.processor(input_ids, scores)
        self.assertTrue(torch.equal(modified_scores, scores))
        self.assertFalse(self.processor.initialized)

        # Now trigger speculation
        input_ids = torch.tensor([[1, 2, 10]])

        modified_scores = self.processor(input_ids, scores)

        self.assertTrue(
            torch.equal(
                modified_scores,
                scores.masked_fill(
                    torch.ones_like(scores, dtype=torch.bool).scatter_(1, torch.tensor([[20, 30, 40, 50]]), False),
                    float('-inf')
                )
            )
        )

        self.assertTrue(self.processor.initialized)
        self.assertEqual({self.a.start_state}, self.decoding_state.automaton_state)
        self.assertFalse(self.decoding_state.speculating)
        self.assertFalse(self.decoding_state.speculating_truncated)
        self.assertIsNone(self.decoding_state.speculative_tokens)
        self.assertEqual(0, self.decoding_state.speculative_confirmed_length)

        input_ids = torch.tensor([[1, 2, 10, 40]])
        scores = torch.randn(1, 100)
        modified_scores = self.processor(input_ids, scores)

        self.assertTrue(
            torch.equal(
                modified_scores,
                scores.masked_fill(
                    torch.ones_like(scores, dtype=torch.bool).scatter_(1, torch.tensor([[50]]), False),
                    float('-inf')
                )
            )
        )

        self.assertTrue(self.processor.initialized)
        self.assertEqual(self.sa.get_state_after_span([40]), self.decoding_state.automaton_state)

        self.assertFalse(self.decoding_state.speculating)
        self.assertFalse(self.decoding_state.speculating_truncated)
        self.assertIsNone(self.decoding_state.speculative_tokens)
        self.assertEqual(0, self.decoding_state.speculative_confirmed_length)


class TestSpeculativeExtractivelyGuidedLogitsProcessor(unittest.TestCase):

    def setUp(self):
        self.sa = SuffixAutomaton([20, 30, 40, 50], ending=[0])
        self.a = ExtractiveGuidanceAutomatonManager(self.sa)
        self.decoding_state = DecodingState(
            automaton_state={self.a.start_state},
            speculating=True,
            speculating_truncated=False,
            speculative_tokens=torch.tensor([[30, 40]]),
            speculative_confirmed_length=0,

        )
        self.processor = ExtractivelyGuidedLogitsProcessor(
            decoding_state=self.decoding_state,
            a=self.a,
            trigger=lambda x: torch.any(x == 10).item()
        )

    def test_speculative_truncation(self):
        input_ids = torch.tensor([[1, 2, 10, 20]])
        scores = torch.randn(1, 100)

        # First speculative token is 30, but end token has higher score
        scores[0, 0] = 5.0  # end token
        scores[0, 30] = 3.0  # speculative token

        modified_scores = self.processor(input_ids, scores)

        expected_scores = scores.masked_fill(
            torch.ones_like(scores, dtype=torch.bool).scatter_(1, torch.tensor([[0, 20, 30, 40, 50]]), False),
            float('-inf')
        )
        self.assertTrue(
            torch.equal(
                modified_scores,
                expected_scores
            )
        )

        self.assertTrue(self.decoding_state.speculating_truncated)
        self.assertEqual(0, self.decoding_state.speculative_confirmed_length)

    def test_speculative_already_truncated(self):
        input_ids = torch.tensor([[1, 2, 10, 20]])
        scores = torch.randn(1, 100)

        self.decoding_state.speculating_truncated = True

        modified_scores = self.processor(input_ids, scores)

        self.assertTrue(
            torch.equal(
                modified_scores,
                scores
            )
        )

        self.assertTrue(self.decoding_state.speculating_truncated)
        self.assertEqual(0, self.decoding_state.speculative_confirmed_length)

    def test_speculative_confirmation(self):
        input_ids = torch.tensor([[1, 2, 10, 20]])
        scores = torch.randn(1, 100)

        # First speculative token is 30, and it has higher score than end token
        scores[0, 0] = 3.0  # end token
        scores[0, 30] = 5.0  # speculative token
        self.decoding_state.speculative_tokens = torch.tensor([[30, 40]])

        modified_scores = self.processor(input_ids, scores)

        self.assertTrue(
            torch.equal(
                modified_scores,
                scores.masked_fill(
                    torch.ones_like(scores, dtype=torch.bool).scatter_(1, torch.tensor([[30]]), False),
                    float('-inf')
                )
            )
        )

        self.assertFalse(self.decoding_state.speculating_truncated)
        self.assertEqual(1, self.decoding_state.speculative_confirmed_length)
        self.assertEqual(
            self.sa.step(self.a.start_state, 30),
            self.decoding_state.automaton_state
        )


class TestExtractiveSteeringLogitsProcessor(unittest.TestCase):
    def setUp(self):
        self.sa = SuffixAutomaton([20, 30, 40, 50])
        self.a = ExtractiveGuidanceAutomatonManager(self.sa)

        self.decoding_state = DecodingState(
            automaton_state={self.a.start_state},
            speculating=False
        )

        self.processor = ExtractiveSteeringLogitsProcessor(
            decoding_state=self.decoding_state,
            a=self.a,
            target_mass=0.9
        )

    def test_steering(self):
        input_ids = torch.tensor([[1, 2]])
        scores = torch.randn(1, 100)

        mask = self.a.next_tokens_mask(self.decoding_state.automaton_state, 100, scores.device)
        ext_mask = ~mask

        # Make valid tokens have very low mass
        scores.fill_(0.0)
        scores[0, ext_mask[0]] = -10.0

        modified_scores = self.processor(input_ids, scores)

        probs = torch.softmax(modified_scores, dim=-1)
        valid_prob_mass = probs[0, ext_mask[0]].sum().item()

        self.assertAlmostEqual(valid_prob_mass, 0.9, places=4)

    def test_steering_no_bias_needed(self):
        input_ids = torch.tensor([[1, 2]])
        scores = torch.randn(1, 100)

        mask = self.a.next_tokens_mask(self.decoding_state.automaton_state, 100, scores.device)
        ext_mask = ~mask

        # Make valid tokens already have > 0.9 mass
        scores.fill_(-10.0)
        scores[0, ext_mask[0]] = 10.0

        modified_scores = self.processor(input_ids, scores)

        # Should be unchanged
        self.assertTrue(torch.equal(scores, modified_scores))

    def test_state_advancement_and_reset(self):
        input_ids = torch.tensor([[1, 2]])
        scores = torch.randn(1, 100)

        _ = self.processor(input_ids, scores)
        self.assertTrue(self.processor.initialized)
        self.assertEqual({self.a.start_state}, self.decoding_state.automaton_state)

        input_ids = torch.tensor([[1, 2, 20]])
        _ = self.processor(input_ids, scores)
        expected_state = self.a.step({self.a.start_state}, 20)
        self.assertEqual(expected_state, self.decoding_state.automaton_state)

        # reset when token is invalid (assuming 99 is invalid)
        input_ids = torch.tensor([[1, 2, 20, 99]])
        _ = self.processor(input_ids, scores)

        self.assertEqual({self.a.start_state}, self.decoding_state.automaton_state)
        self.assertTrue(self.processor.initialized)

        input_ids = torch.tensor([[1, 2, 20, 99, 30]])
        _ = self.processor(input_ids, scores)
        expected_state = self.a.step({self.a.start_state}, 30)
        self.assertEqual(expected_state, self.decoding_state.automaton_state)
        self.assertTrue(self.processor.initialized)



