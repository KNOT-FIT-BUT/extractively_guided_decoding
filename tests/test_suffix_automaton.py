import copy
from unittest import TestCase

import torch

from extractivelyguidedgeneration.prefix_tree import PrefixTree
from extractivelyguidedgeneration.suffix_automaton import SuffixAutomaton, State, InitAutomaton, \
    ExtractiveGuidanceAutomatonManager


class TestSuffixAutomaton(TestCase):
    def test_suffix_automaton_basic(self):

        sa = SuffixAutomaton([1, 2, 3, 4, 2, 3])

        self.assertTrue(sa.contains([1, 2, 3]))
        self.assertTrue(sa.contains([2, 3, 4]))
        self.assertTrue(sa.contains([3, 4, 2, 3]))
        self.assertFalse(sa.contains([4, 3, 2]))
        self.assertFalse(sa.contains([1, 3, 2]))

    def test_suffix_automaton_empty(self):
        sa = SuffixAutomaton([])

        self.assertFalse(sa.contains([1]))
        self.assertTrue(sa.contains([]))

    def test_get_state_after_span(self):
        sa = SuffixAutomaton([1, 2, 3, 4, 2, 3])
        states = sa.get_state_after_span([2, 3])
        self.assertIsNotNone(states)
        self.assertEqual(1, len(states))
        state = next(iter(states))
        self.assertEqual(state.node['len'], 2)

        state_none = sa.get_state_after_span([4, 3, 2])
        self.assertIsNone(state_none)

    def test_get_state_after_span_non_deterministic(self):
        sa = SuffixAutomaton([1, 2, 3, 4, 2, 3, 4, 5, 6], ending=[2, 7])
        state = sa.get_state_after_span([2])

        self.assertEqual(2, len(state))

    def test_next_token(self):
        sa = SuffixAutomaton([1, 2, 5, 4, 2, 3])
        state = sa.get_state_after_span([1, 2])

        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_token = sa.next_tokens(state)
        self.assertSetEqual(next_token, {5})

        state_none = sa.get_state_after_span([2])

        self.assertEqual(1, len(state_none))
        state_none = next(iter(state_none))

        next_tokens = sa.next_tokens(state_none)
        self.assertSetEqual(next_tokens, {3, 5})

    def test_next_token_mask(self):
        sa = SuffixAutomaton([1, 2, 5, 4, 2, 3])
        state = sa.get_state_after_span([1, 2])

        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_token = sa.next_tokens_mask(state, 6, torch.device('cpu'))
        expected_mask = torch.ones(6, dtype=torch.bool)
        expected_mask[[5]] = False
        expected_mask = expected_mask.unsqueeze(0)
        self.assertTrue(torch.equal(next_token, expected_mask))

        state_none = sa.get_state_after_span([2])
        self.assertEqual(1, len(state_none))
        state_none = next(iter(state_none))

        next_tokens_none = sa.next_tokens_mask(state_none, 6, torch.device('cpu'))
        expected_mask_none = torch.ones(6, dtype=torch.bool)
        expected_mask_none[[3, 5]] = False
        expected_mask_none = expected_mask_none.unsqueeze(0)
        self.assertTrue(torch.equal(next_tokens_none, expected_mask_none))

    def test_get_longest_direct_continuation(self):
        sa = SuffixAutomaton([1, 2, 3, 4, 2, 3, 4, 5, 6])
        state = sa.get_state_after_span([2])

        self.assertEqual(1, len(state))

        state = next(iter(state))

        continuation = sa.get_longest_direct_continuation(state)
        self.assertListEqual(continuation, [3, 4])

    def test_extend_and_contains(self):
        sa = SuffixAutomaton([1, 2])
        self.assertTrue(sa.contains([1, 2]))
        self.assertFalse(sa.contains([2, 3]))

        sa.extend(3)
        self.assertTrue(sa.contains([1, 2, 3]))
        self.assertTrue(sa.contains([2, 3]))
        self.assertFalse(sa.contains([3, 4]))

    def test_suffix_automaton_with_ending_sequence(self):
        sa = SuffixAutomaton([1, 2, 3, 4], ending=[-1])
        self.assertTrue(sa.contains([1, 2, 3, 4, -1]))
        self.assertTrue(sa.contains([2, 3, -1]))
        self.assertTrue(sa.contains([-1]))
        self.assertTrue(sa.contains([3, -1]))
        self.assertTrue(sa.contains([3]))
        self.assertTrue(sa.contains([1, 2, 3]))

        self.assertFalse(sa.contains([1, 2, 3, 4, -2, -1]))
        self.assertFalse(sa.contains([4, -1, -2, 3]))
        self.assertFalse(sa.contains([5, -1]))

    def test_next_tokens_with_ending_sequence(self):
        sa = SuffixAutomaton([1, 2, 3], ending=[-1])
        state = sa.get_state_after_span([2, 3])

        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_tokens = sa.next_tokens(state)
        self.assertSetEqual(next_tokens, {-1})

        next_tokens_start = sa.next_tokens(State(sa, 0))
        self.assertSetEqual(next_tokens_start, {1, 2, 3, -1})

        state = sa.get_state_after_span([2, -1])

        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_tokens = sa.next_tokens(state)
        self.assertSetEqual(next_tokens, set())

    def test_next_tokens_mask_with_ending_sequence(self):
        sa = SuffixAutomaton([1, 2, 3], ending=[0])
        state = sa.get_state_after_span([2, 3])

        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_tokens = sa.next_tokens_mask(state, 5, torch.device('cpu'))
        expected_mask = torch.ones(5, dtype=torch.bool)
        expected_mask[[0]] = False
        expected_mask = expected_mask.unsqueeze(0)
        self.assertTrue(torch.equal(next_tokens, expected_mask))

        state = sa.get_state_after_span([2, 0])
        self.assertEqual(1, len(state))

        state = next(iter(state))
        next_tokens = sa.next_tokens_mask(state, 5, torch.device('cpu'))
        expected_mask = torch.ones(5, dtype=torch.bool)
        expected_mask = expected_mask.unsqueeze(0)
        self.assertTrue(torch.equal(next_tokens, expected_mask))

    def check_topological_sort(self, sa: SuffixAutomaton, sorted_states: list[State]):
        self.assertEqual(len(sa.nodes), len(sorted_states))
        position = {state.node_index: idx for idx, state in enumerate(sorted_states)}

        for state in sorted_states:
            for char, next_states in state.node['next'].items():
                for next_state in next_states:
                    self.assertLess(
                        position[state.node_index],
                        position[next_state.node_index],
                        msg=f"State {state} comes after its next state {next_state} in topological sort."
                    )

    def test_topological_sort(self):
        sa = SuffixAutomaton([1, 2, 3, 4, 2, 3])
        sorted_states = sa.topological_sort()
        self.check_topological_sort(sa, sorted_states)

    def test_topological_sort_with_ending(self):
        sa_ending = SuffixAutomaton([1, 2, 3, 4, 2, 3], ending=[-1])
        sorted_states_ending = sa_ending.topological_sort()
        self.check_topological_sort(sa_ending, sorted_states_ending)


class TestSuffixAutomatonTokenConversion(TestCase):
    def setUp(self):
        self.token_tree = PrefixTree([
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"!", 8),
            (b"Hello", 9),
            (b"world", 10),
            (b"Hel", 11),
            (b"lo", 12),
            (b"or", 13),
        ])
        self.sa = SuffixAutomaton([ord(c) for c in "Hello world!"])
        self.sa_t = copy.deepcopy(self.sa)
        self.sa_t.token_conversion(self.token_tree, track_direct=True)

    def compare_states(self, a: set[State], b: set[State]):
        self.assertEqual(len(a), len(b), msg=f"State sets have different lengths: {len(a)} vs {len(b)}")
        for state_a in a:
            found = False
            for state_b in b:

                if state_a.node_index == state_b.node_index and state_a.automaton.__class__ == state_b.automaton.__class__:
                    found = True
                    break
            self.assertTrue(found, msg=f"State {state_a} from set A not found in set B")

    def test_token_conversion_check_single_byte(self):

        self.compare_states(
            self.sa.get_state_after_span(b"H"),
            self.sa_t.get_state_after_span([0])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"e"),
            self.sa_t.get_state_after_span([1])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"l"),
            self.sa_t.get_state_after_span([2])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"o"),
            self.sa_t.get_state_after_span([3])
        )
        self.compare_states(
            self.sa.get_state_after_span(b" "),
            self.sa_t.get_state_after_span([4])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"w"),
            self.sa_t.get_state_after_span([5])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"r"),
            self.sa_t.get_state_after_span([6])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"d"),
            self.sa_t.get_state_after_span([7])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"!"),
            self.sa_t.get_state_after_span([8])
        )

    def test_token_conversion_check_single_token_multi_byte(self):
        self.compare_states(
            self.sa.get_state_after_span(b"Hello"),
            self.sa_t.get_state_after_span([9])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"world"),
            self.sa_t.get_state_after_span([10])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"Hel"),
            self.sa_t.get_state_after_span([11])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"lo"),
            self.sa_t.get_state_after_span([12])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"or"),
            self.sa_t.get_state_after_span([13])
        )

    def test_token_conversion_check_multi_byte_multiple_tokens(self):
        self.compare_states(
            self.sa.get_state_after_span(b"Hello world!"),
            self.sa_t.get_state_after_span([9, 4, 10, 8])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"lo w"),
            self.sa_t.get_state_after_span([12, 4, 5])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"Hello"),
            self.sa_t.get_state_after_span([11, 12])
        )

    def test_get_longest_direct_continuation_token_level(self):
        state = self.sa_t.get_state_after_span([1])  # "e"
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [2, 12, 4, 10, 8])  # "llo world!"

        state = self.sa_t.get_state_after_span([9])  # "Hello "
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [4, 10, 8])  # " world!"

    def test_get_longest_direct_continuation_token_level_no_direct(self):
        continuation = self.sa_t.get_longest_direct_continuation_token_level(State(self.sa_t, 0))  # Start state
        self.assertListEqual(continuation, [])  # No direct continuation

        state = self.sa_t.get_state_after_span([2])  # " "
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [])  # No direct continuation


class TestSuffixAutomatonTokenConversionWithEnding(TestCase):
    def setUp(self):
        self.token_tree = PrefixTree([
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"!", 8),
            (b"Hello", 9),
            (b"world", 10),
            (b"Hel", 11),
            (b"lo", 12),
            (b"or", 13),
            (b"</ext", 14),
            (b">", 15),
            (b"<", 16),
            (b"/", 17),
            (b"x", 18),
            (b"t", 19),
        ])
        self.sa = SuffixAutomaton([ord(c) for c in "Hello world!"], ending="</ext>".encode())
        self.sa_t = copy.deepcopy(self.sa)
        self.sa_t.token_conversion(self.token_tree, track_direct=True)

        self.sa_non_deter = SuffixAutomaton([ord(c) for c in "Hello <world>!"], ending="</ext>".encode())
        self.sa_t_non_deter = copy.deepcopy(self.sa_non_deter)
        self.sa_t_non_deter.token_conversion(self.token_tree, track_direct=True)

    def compare_states(self, a: set[State], b: set[State]):
        self.assertEqual(len(a), len(b), msg=f"State sets have different lengths: {len(a)} vs {len(b)}")
        for state_a in a:
            found = False
            for state_b in b:

                if state_a.node_index == state_b.node_index and state_a.automaton.__class__ == state_b.automaton.__class__:
                    found = True
                    break
            self.assertTrue(found, msg=f"State {state_a} from set A not found in set B")

    def test_next_next_tokens(self):
        state = self.sa_t.get_state_after_span([0])  # "H"
        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_tokens = self.sa_t.next_tokens(state)
        self.assertSetEqual(next_tokens, {1, 14, 16})  # "e", "</ext", "<"

    def test_next_next_tokens_mask(self):
        state = self.sa_t.get_state_after_span([0])  # "H"
        self.assertEqual(1, len(state))
        state = next(iter(state))

        next_tokens_mask = self.sa_t.next_tokens_mask(state, self.token_tree.token_count, torch.device('cpu'))
        expected_mask = torch.ones(self.token_tree.token_count, dtype=torch.bool)
        expected_mask[[1, 14, 16]] = False  # "e", "</ext", "<"
        expected_mask = expected_mask.unsqueeze(0)
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask))

    def test_token_conversion_check_single_byte(self):

        self.compare_states(
            self.sa.get_state_after_span(b"H"),
            self.sa_t.get_state_after_span([0])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"e"),
            self.sa_t.get_state_after_span([1])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"l"),
            self.sa_t.get_state_after_span([2])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"o"),
            self.sa_t.get_state_after_span([3])
        )
        self.compare_states(
            self.sa.get_state_after_span(b" "),
            self.sa_t.get_state_after_span([4])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"w"),
            self.sa_t.get_state_after_span([5])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"r"),
            self.sa_t.get_state_after_span([6])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"d"),
            self.sa_t.get_state_after_span([7])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"!"),
            self.sa_t.get_state_after_span([8])
        )

        # can't be reached with single byte tokens
        self.assertIsNone(self.sa.get_state_after_span(b">"))
        self.assertIsNone(self.sa_t.get_state_after_span([15]))

    def test_token_conversion_check_single_token_multi_byte(self):
        self.compare_states(
            self.sa.get_state_after_span(b"Hello"),
            self.sa_t.get_state_after_span([9])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"world"),
            self.sa_t.get_state_after_span([10])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"Hel"),
            self.sa_t.get_state_after_span([11])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"lo"),
            self.sa_t.get_state_after_span([12])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"or"),
            self.sa_t.get_state_after_span([13])
        )

        self.compare_states(
            self.sa.get_state_after_span(b"</ext"),
            self.sa_t.get_state_after_span([14])
        )

    def test_token_conversion_check_multi_byte_multiple_tokens(self):
        self.compare_states(
            self.sa.get_state_after_span(b"Hello world!"),
            self.sa_t.get_state_after_span([9, 4, 10, 8])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"lo w"),
            self.sa_t.get_state_after_span([12, 4, 5])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"Hello"),
            self.sa_t.get_state_after_span([11, 12])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"</ext>"),
            self.sa_t.get_state_after_span([14, 15])
        )
        self.compare_states(
            self.sa.get_state_after_span(b"Hello</ext>"),
            self.sa_t.get_state_after_span([11, 12, 14, 15])
        )

    def test_token_conversion_non_deterministic(self):
        # two possible branches
        orig = self.sa_non_deter.get_state_after_span(b"Hello <")
        converted = self.sa_t_non_deter.get_state_after_span([9, 4, 16])
        self.assertEqual(len(orig), 2)
        self.compare_states(
            orig,
            converted
        )

        # multiple branches collapse into one after consuming more
        # substrings
        orig = self.sa_non_deter.get_state_after_span(b"Hello <world")
        converted = self.sa_t_non_deter.get_state_after_span([9, 4, 16, 10])
        self.assertEqual(len(orig), 1)
        self.compare_states(
            orig,
            converted
        )

        # ending
        orig = self.sa_non_deter.get_state_after_span(b"Hello </ext")
        converted = self.sa_t_non_deter.get_state_after_span([9, 4, 14])
        self.assertEqual(len(orig), 1)
        self.compare_states(
            orig,
            converted
        )

    def test_get_longest_direct_continuation_token_level(self):
        state = self.sa_t.get_state_after_span([1])  # "e"
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [2, 12, 4, 10, 8, 14, 15])  # "llo world!"

        state = self.sa_t.get_state_after_span([9])  # "Hello "
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [4, 10, 8, 14, 15])  # " world!"

    def test_get_longest_direct_continuation_token_level_no_direct(self):
        continuation = self.sa_t.get_longest_direct_continuation_token_level(State(self.sa_t, 0))  # Start state
        self.assertListEqual(continuation, [])  # No direct continuation

        state = self.sa_t.get_state_after_span([2])  # " "
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [])  # No direct continuation

    def test_get_state_after_span_non_deterministic(self):
        state = self.sa_t_non_deter.get_state_after_span([9, 4, 16])  # "Hello <"
        self.assertEqual(2, len(state))


class TestInitAutomaton(TestCase):

    def setUp(self):
        self.a = InitAutomaton([1, 2, 3])

    def test_basic(self):
        # it accepts anything
        self.assertTrue(self.a.contains([1, 2, 3]))
        self.assertTrue(self.a.contains([2, 3, 4]))
        self.assertTrue(self.a.contains([3, 4, 2, 3]))
        self.assertTrue(self.a.contains([4, 3, 2]))
        self.assertTrue(self.a.contains([1, 3, 2]))

    def test_empty(self):
        with self.assertRaises(ValueError):
            _ = InitAutomaton([])

    def test_get_state_after_span_in_init_sequence(self):
        state = self.a.get_state_after_span([1])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 1)

        state = self.a.get_state_after_span([1, 2])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 2)

        state = self.a.get_state_after_span([1, 2, 3])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 3)

        state = self.a.get_state_after_span([1, 2, 3, 4])
        self.assertIsNone(state)

    def test_get_state_after_span_beyond_init_sequence(self):
        state = self.a.get_state_after_span([1, 2, 4])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 0)

        state = self.a.get_state_after_span([1, 4])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 0)

        state = self.a.get_state_after_span([4])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 0)

        state = self.a.get_state_after_span([4, 7, 8])
        self.assertIsNotNone(state)

        self.assertEqual(1, len(state))
        state = next(iter(state))
        self.assertEqual(state.automaton, self.a)
        self.assertEqual(state.node_index, 0)

    def test_next_tokens(self):
        # we can accept anything
        self.assertIsNone(self.a.next_tokens(State(self.a, 0)))
        self.assertIsNone(self.a.next_tokens(State(self.a, 1)))
        self.assertIsNone(self.a.next_tokens(State(self.a, 2)))
        # last leads to suffix automaton, but this automaton is not connected, thus we expect empty set
        self.assertEqual(set(), self.a.next_tokens(State(self.a, 3)))

    def test_next_tokens_mask(self):
        # we can accept anything
        mask = self.a.next_tokens_mask(State(self.a, 0), 10, torch.device('cpu'))
        self.assertIsNone(mask)

        mask = self.a.next_tokens_mask(State(self.a, 1), 10, torch.device('cpu'))
        self.assertIsNone(mask)

        mask = self.a.next_tokens_mask(State(self.a, 2), 10, torch.device('cpu'))
        self.assertIsNone(mask)

        expected_mask = torch.ones(10, dtype=torch.bool).unsqueeze(0)
        mask = self.a.next_tokens_mask(State(self.a, 3), 10, torch.device('cpu'))
        self.assertTrue(torch.equal(mask, expected_mask))

    def test_get_longest_direct_continuation(self):
        self.assertEqual([], self.a.get_longest_direct_continuation(State(self.a, 0)))
        self.assertEqual([], self.a.get_longest_direct_continuation(State(self.a, 1)))
        self.assertEqual([], self.a.get_longest_direct_continuation(State(self.a, 2)))
        self.assertEqual([], self.a.get_longest_direct_continuation(State(self.a, 3)))

    def test_topological_sort(self):
        sorted_states = self.a.topological_sort()
        self.assertSequenceEqual(sorted_states,
                                 [State(self.a, 0), State(self.a, 1), State(self.a, 2), State(self.a, 3)])


class TestInitAutomatonTokenConversion(TestCase):

    def setUp(self):
        self.tokens = [
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b"Hello", 4),
            (b"Out", 5),

        ]
        self.token_tree = PrefixTree(self.tokens)
        self.extended_tokens = list(self.tokens) + [
            (b"beforeH", len(self.tokens)),
            (b"beforeHmiddleH", len(self.tokens) + 1),
            (b"beforeHmiddleHe", len(self.tokens) + 2),
        ]
        self.token_tree_extended = PrefixTree(self.extended_tokens)
        self.a = InitAutomaton([ord(c) for c in "Hello"])
        self.a_t = copy.deepcopy(self.a)
        self.a_t.token_conversion(self.token_tree, track_direct=True)

    def compare_states(self, a: set[State], b: set[State]):
        self.assertEqual(len(a), len(b), msg=f"State sets have different lengths: {len(a)} vs {len(b)}")
        for state_a in a:
            found = False
            for state_b in b:

                if state_a.node_index == state_b.node_index and state_a.automaton.__class__ == state_b.automaton.__class__:
                    found = True
                    break
            self.assertTrue(found, msg=f"State {state_a} from set A not found in set B")

    def test_next_prefixes(self):
        # init state
        gen = self.a.next_prefixes(State(self.a, 0), self.token_tree.root)
        self.assertEqual(len(self.token_tree.root.children), sum(1 for _ in gen))

        # first init
        gen = self.a.next_prefixes(State(self.a, 1), self.token_tree.get_node(b"H"))
        self.assertEqual(len(self.token_tree.get_node(b"H").children), sum(1 for _ in gen))

        # whole init
        gen = self.a.next_prefixes(State(self.a, 5), self.token_tree.get_node(b"Hello"))
        self.assertEqual(0, sum(1 for _ in gen))

    def test_propagate_start_state(self):
        propagated = list(self.a.propagate(State(self.a, 0), self.token_tree_extended.root, State(self.a, 0), True))
        self.assertEqual(len(self.extended_tokens), len(propagated))
        for finished_token, is_direct, next_state in propagated:
            self.assertFalse(is_direct)
            if finished_token in {0, 6, 7}:  # "H", "beforeH", "beforeHmiddleH"
                self.assertEqual(State(self.a, 1), next_state)
            elif finished_token in {8}:  # "beforeHmiddleHe"
                self.assertEqual(State(self.a, 2), next_state)
            elif finished_token in {4}:  # "Hello"
                self.assertEqual(State(self.a, 5), next_state)
            else:
                self.assertEqual(State(self.a, 0), next_state,
                                 msg=f"Token {finished_token} leading to unexpected state {next_state}")

    def test_propagate_middle_state(self):
        propagated = list(self.a.propagate(State(self.a, 2), self.token_tree_extended.root, State(self.a, 2), True))
        self.assertEqual(len(self.extended_tokens), len(propagated))
        for finished_token, is_direct, next_state in propagated:
            self.assertFalse(is_direct)

            if finished_token in {2}:  # "l"
                self.assertEqual(State(self.a, 3), next_state)
            elif finished_token in {0, 6, 7}:  # "H", "beforeH", "beforeHmiddleH"
                self.assertEqual(State(self.a, 1), next_state)
            elif finished_token in {8}:  # "beforeHmiddleHe"
                self.assertEqual(State(self.a, 2), next_state)
            elif finished_token in {4}:  # "Hello"
                self.assertEqual(State(self.a, 5), next_state)
            else:
                self.assertEqual(State(self.a, 0), next_state,
                                 msg=f"Token {finished_token} leading to unexpected state {next_state}")

        # check following
        for i, node in enumerate(self.a.nodes):
            if i == 5:
                self.assertTrue("following" in node)
                self.assertSequenceEqual(
                    [(self.token_tree_extended.get_node(b"Hello"), State(self.a, 2), False)],
                    node["following"]
                )
            else:
                self.assertTrue(
                    "following" not in node or len(node["following"]) == 0
                )

    def test_propagate_middle_state_middle_prefix(self):
        propagated = list(self.a_t.propagate(State(self.a, 2), self.token_tree_extended.get_node(b"He"), State(self.a, 0)))
        self.assertSequenceEqual(
            [(4, False, State(self.a, 5))],
            propagated
        )

    def test_prepare_from_propagation_start_state(self):
        dummy_a = InitAutomaton([ord(c) for c in "test"])
        self.a.prepare_from_propagation(
            State(self.a, 0),
            [
                (self.token_tree_extended.root, State(self.a, 0), True),
                (self.token_tree_extended.get_node(b"Ou"), State(dummy_a, 0), True),
            ],
            True
        )

        self.assertEqual(
            self.a.nodes[0]['next_token'],
            {
                0: {State(self.a, 1)},
                1: {State(self.a, 0)},
                2: {State(self.a, 0)},
                3: {State(self.a, 0)},
                4: {State(self.a, 5)},
                5: {State(self.a, 0)},
                6: {State(self.a, 1)},
                7: {State(self.a, 1)},
                8: {State(self.a, 2)}
            }
        )

        for node in self.a.nodes[1:]:
            self.assertTrue("next_token" not in node or len(node["next_token"]) == 0)

        self.assertEqual(
            dummy_a.nodes[0]['next_token'],
            {
                5: {State(self.a, 0)}
            }
        )

        for node in dummy_a.nodes[1:]:
            self.assertTrue("next_token" not in node or len(node["next_token"]) == 0)

    def test_prepare_for_token_conversion(self):
        dummy_a = InitAutomaton([ord(c) for c in "test"])
        self.a.prepare_for_token_conversion(
            self.token_tree_extended,
            track_direct=True,
            propagate_following=[
                (self.token_tree_extended.get_node(b"Ou"), State(dummy_a, 0), True),
            ]
        )

        gt = {
                #None: {State(self.a, 0)},  # any other token leads to start
                0: {State(self.a, 1)},
                4: {State(self.a, 5)},
                6: {State(self.a, 1)},
                7: {State(self.a, 1)},
                8: {State(self.a, 2)}
            }
        gt.update({i: {State(self.a, 0)} for _, i in self.extended_tokens if i not in gt})

        self.assertEqual(
            self.a.nodes[0]['next_token'],
            gt
        )

        gt = {
            #None: {State(self.a, 0)},  # any other token leads to start
            0: {State(self.a, 1)},
            4: {State(self.a, 5)},
            6: {State(self.a, 1)},
            7: {State(self.a, 1)},
            8: {State(self.a, 2)},
            1: {State(self.a, 2)},
        }
        gt.update({i: {State(self.a, 0)} for _, i in self.extended_tokens if i not in gt})

        self.assertEqual(
            self.a.nodes[1]['next_token'],
            gt
        )

        gt = {
                #None: {State(self.a, 0)},  # any other token leads to start
                0: {State(self.a, 1)},
                4: {State(self.a, 5)},
                6: {State(self.a, 1)},
                7: {State(self.a, 1)},
                8: {State(self.a, 2)},
                2: {State(self.a, 3)}
            }
        gt.update({i: {State(self.a, 0)} for _, i in self.extended_tokens if i not in gt})

        self.assertEqual(
            self.a.nodes[2]['next_token'],
            gt
        )

        gt = {
                #None: {State(self.a, 0)},  # any other token leads to start
                0: {State(self.a, 1)},
                4: {State(self.a, 5)},
                6: {State(self.a, 1)},
                7: {State(self.a, 1)},
                8: {State(self.a, 2)},
                2: {State(self.a, 4)}
            }
        gt.update({i: {State(self.a, 0)} for _, i in self.extended_tokens if i not in gt})

        self.assertEqual(
            self.a.nodes[3]['next_token'],
            gt
        )

        gt = {
                #None: {State(self.a, 0)},  # any other token leads to start
                0: {State(self.a, 1)},
                4: {State(self.a, 5)},
                6: {State(self.a, 1)},
                7: {State(self.a, 1)},
                8: {State(self.a, 2)},
                3: {State(self.a, 5)}
            }

        gt.update({i: {State(self.a, 0)} for _, i in self.extended_tokens if i not in gt})

        self.assertEqual(
            self.a.nodes[4]['next_token'],
            gt
        )

        self.assertTrue(
            'next_token' not in self.a.nodes[5] or len(self.a.nodes[5]['next_token']) == 0
        )

        # propagated from another automaton
        self.assertEqual(
            dummy_a.nodes[0]['next_token'],
            {
                5: {State(self.a, 0)},  # any other token leads to self
            }
        )
        for node in dummy_a.nodes[1:]:
            self.assertTrue("next_token" not in node or len(node["next_token"]) == 0)

    def test_prepare_for_token_conversion_just_propagate(self):
        dummy_a = InitAutomaton([ord(c) for c in "test"])
        self.a.prepare_for_token_conversion(
            self.token_tree_extended,
            track_direct=True,
            propagate_following=[
                (self.token_tree_extended.get_node(b"Ou"), State(dummy_a, 0), True),
            ],
            new_prefix_at_each_state=False
        )
        for node in self.a.nodes:
            self.assertTrue(
                'next_token' not in node or len(node['next_token']) == 0 or (node['next_token'] == {None: {State(self.a, 0)}})
            )

        # check that the propagation from the other automaton is still there
        self.assertEqual(
            dummy_a.nodes[0]['next_token'],
            {
                5: {State(self.a, 0)},  # any other token leads to self
            }
        )
        for node in dummy_a.nodes[1:]:
            self.assertTrue("next_token" not in node or len(node["next_token"]) == 0)

    def test_token_conversion_check_single_byte(self):
        self.compare_states(
            self.a.get_state_after_span(b"H"),
            self.a_t.get_state_after_span([0])
        )
        self.compare_states(
            self.a.get_state_after_span(b"e"),
            self.a_t.get_state_after_span([1])
        )
        self.compare_states(
            self.a.get_state_after_span(b"l"),
            self.a_t.get_state_after_span([2])
        )
        self.compare_states(
            self.a.get_state_after_span(b"o"),
            self.a_t.get_state_after_span([3])
        )

    def test_token_conversion_check_single_token_multi_byte(self):
        self.compare_states(
            self.a.get_state_after_span(b"Hello"),
            self.a_t.get_state_after_span([4])
        )
        self.compare_states(
            self.a.get_state_after_span(b"Out"),
            self.a_t.get_state_after_span([5])
        )

    def test_token_conversion_check_multi_byte_multiple_tokens(self):
        self.compare_states(
            self.a.get_state_after_span(b"Hello"),
            self.a_t.get_state_after_span([0, 1, 2, 2, 3])
        )
        self.compare_states(
            self.a.get_state_after_span(b"Hello"),
            self.a_t.get_state_after_span([4])
        )
        self.compare_states(
            self.a.get_state_after_span(b"HellH"),
            self.a_t.get_state_after_span([0, 1, 2, 2, 0])
        )
        self.compare_states(
            self.a.get_state_after_span(b"HellOut"),
            self.a_t.get_state_after_span([0, 1, 2, 2, 5])
        )

    def test_get_longest_direct_continuation_token_level(self):
        state = self.a_t.get_state_after_span([1])  # "e"
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.a_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [])

        state = self.a_t.get_state_after_span([4])  # "Hello"
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.a_t.get_longest_direct_continuation_token_level(state)
        self.assertListEqual(continuation, [])  # No continuation


class TestExtractiveGuidanceAutomatonManager(TestCase):

    def setUp(self):
        self.tokens = [
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"!", 8),
            (b"Hello", 9),
            (b"world", 10),
            (b"Hel", 11),
            (b"lo", 12),
            (b"or", 13),
            (b"</ext", 14),
            (b">", 15),
            (b"<ext", 16),
            (b"<", 17),
            (b"x", 18),
            (b"t", 19),
            (b"/", 20),
        ]
        self.sa = SuffixAutomaton(b"Hello world!", ending=b"</ext>")
        self.init_a = InitAutomaton(b"<ext>")
        self.egam = ExtractiveGuidanceAutomatonManager(
            self.sa,
            self.init_a,
            True,
            True
        )

    def test_start_state(self):
        self.assertEqual(State(self.init_a, 0), self.egam.start_state)

    def test_start_state_no_init(self):
        egam = ExtractiveGuidanceAutomatonManager(
            self.sa
        )
        self.assertEqual(State(self.sa, 0), egam.start_state)

    def test_step(self):
        state = self.egam.start_state
        self.assertEqual(state, State(self.init_a, 0))

        state = {state}

        state = self.egam.step(state, ord("<"))
        self.assertEqual(state, {State(self.init_a, 1)})

        state = self.egam.step(state, ord("u"))
        self.assertEqual(state, {State(self.init_a, 0)})

        # step through init
        state = self.egam.step(state, ord("<"))
        self.assertEqual(state, {State(self.init_a, 1)})

        state = self.egam.step(state, ord("e"))
        self.assertEqual(state, {State(self.init_a, 2)})

        state = self.egam.step(state, ord("x"))
        self.assertEqual(state, {State(self.init_a, 3)})

        state = self.egam.step(state, ord("t"))
        self.assertEqual(state, {State(self.init_a, 4)})

        state = self.egam.step(state, ord(">"))
        self.assertEqual(state, {State(self.init_a, 5)})

        # step into invalid state
        state_invalid = self.egam.step(state, ord("X"))
        self.assertIsNone(state_invalid)

    def test_next_tokens(self):
        # start state
        next_tokens = self.egam.next_tokens({State(self.init_a, 0)})
        self.assertIsNone(next_tokens)

        # middle of init
        next_tokens = self.egam.next_tokens({State(self.init_a, 2)})
        self.assertIsNone(next_tokens)

        # inside suffix automaton
        next_tokens = self.egam.next_tokens(self.sa.get_state_after_span(b"Hello"))
        self.assertEqual({ord(' '), ord('<')}, next_tokens)

        # ending
        next_tokens = self.egam.next_tokens(self.sa.get_state_after_span(b"Hello </"))
        self.assertEqual({ord('e')}, next_tokens)

        # entering free after extractive
        next_tokens = self.egam.next_tokens(self.sa.get_state_after_span(b"Hello </ext>"))
        self.assertIsNone(next_tokens)

    def test_next_tokens_mask(self):
        # start state
        next_tokens_mask = self.egam.next_tokens_mask({State(self.init_a, 0)}, 256, torch.device('cpu'))
        self.assertIsNone(next_tokens_mask)

        # middle of init
        next_tokens_mask = self.egam.next_tokens_mask({State(self.init_a, 2)}, 256, torch.device('cpu'))
        self.assertIsNone(next_tokens_mask)

        # inside suffix automaton
        next_tokens_mask = self.egam.next_tokens_mask(self.sa.get_state_after_span(b"Hello"), 256, torch.device('cpu'))
        expected_mask = torch.ones(256, dtype=torch.bool)
        expected_mask[[ord(' '), ord('<')]] = False
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask.unsqueeze(0)))

        # ending
        next_tokens_mask = self.egam.next_tokens_mask(self.sa.get_state_after_span(b"Hello </"), 256, torch.device('cpu'))
        expected_mask = torch.ones(256, dtype=torch.bool)
        expected_mask[ord('e')] = False
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask.unsqueeze(0)))

        # entering free after extractive
        next_tokens_mask = self.egam.next_tokens_mask(self.sa.get_state_after_span(b"Hello </ext>"), 256, torch.device('cpu'))
        self.assertIsNone(next_tokens_mask)

    def test_contains_non_entering_sequence(self):
        self.assertTrue(b"This is just simple plain text outside of the init sequence." in self.egam)
        self.assertTrue(b"I am almost at the end</ext>" in self.egam)
        self.assertTrue(b"I am almost entering <exile>" in self.egam)
        self.assertTrue(b"I am almost entering <extr" in self.egam)

    def test_contains_entering_sequence_valid(self):
        self.assertTrue(b"<ext>" in self.egam)
        self.assertTrue(b"<ext" in self.egam)
        self.assertTrue(b"<ext>Hello</ext>" in self.egam)
        self.assertTrue(b"<ext>Hello world!</ext>" in self.egam)
        self.assertTrue(b"<ext>Hello world!</ext> And then some more text" in self.egam)
        self.assertTrue(b"Different text <ext>Hello world!</ext>" in self.egam)
        self.assertTrue(b"Different text <ext>Hello world!</ext> And then some more text" in self.egam)

    def test_contains_entering_sequence_invalid(self):
        self.assertFalse(b"<ext>And then some more text" in self.egam)
        self.assertFalse(b"<ext>Hello there</ext> And then some more text" in self.egam)
        self.assertFalse(b"Different text <ext>aha Hello world!</ext> And then some more text" in self.egam)

    def test_get_longest_direct_continuation(self):
        state = self.sa.get_state_after_span(b"Hello ")
        continuation = self.egam.get_longest_direct_continuation(state)
        self.assertSequenceEqual(b"world!</ext>", bytes(continuation))


class TestExtractiveGuidanceAutomatonManagerTokenConversion(TestCase):

    def setUp(self):
        self.tokens = [
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"!", 8),
            (b"Hello", 9),
            (b"world", 10),
            (b"Hel", 11),
            (b"lo", 12),
            (b"or", 13),
            (b"</ext", 14),
            (b">", 15),
            (b"<ext", 16),
            (b"<", 17),
            (b"x", 18),
            (b"t", 19),
            (b"/", 20),
        ]
        self.token_tree = PrefixTree(self.tokens)
        self.sa = SuffixAutomaton(b"Hello world!", ending=b"</ext>")

        self.init_a = InitAutomaton(b"<ext>")
        self.init_a.prepare_for_token_conversion(
            self.token_tree,
            track_direct=True
        )

        self.egam = ExtractiveGuidanceAutomatonManager(
            self.sa,
            self.init_a,
            True,
            False
        )
        self.egam.token_conversion(
            token_tree=self.token_tree,
            track_direct=True
        )

    def test_step(self):
        state = self.egam.start_state
        self.assertEqual(state, State(self.init_a, 0))

        state = {state}

        state = self.egam.step(state, 17)  # "<"
        self.assertEqual(state, {State(self.init_a, 1)})

        state = self.egam.step(state, 0)  # "H"
        self.assertEqual(state, {State(self.init_a, 0)})  # back

        # step through init
        state = self.egam.step(state, 17)  # "<"
        self.assertEqual(state, {State(self.init_a, 1)})

        state = self.egam.step(state, 1)  # "e"
        self.assertEqual(state, {State(self.init_a, 2)})

        state = self.egam.step(state, 18)  # "x"
        self.assertEqual(state, {State(self.init_a, 3)})

        state = self.egam.step(state, 19)  # "t"
        self.assertEqual(state, {State(self.init_a, 4)})

        state = self.egam.step(state, 15)  # ">"
        self.assertEqual(state, {State(self.init_a, 5)})

        # step into invalid state
        state_invalid = self.egam.step(state, 20)  # "/"
        self.assertIsNone(state_invalid)

    def test_contains_non_entering_sequence(self):
        self.assertTrue([0, 1, 2, 2, 3] in self.egam)
        self.assertTrue([0, 1, 2, 14, 15] in self.egam)
        self.assertTrue([0, 1, 2, 17, 1, 18, 2, 1, 15] in self.egam)

    def test_contains_entering_sequence_valid(self):
        self.assertTrue([16, 15] in self.egam)  # "<ext>"
        self.assertTrue([17, 1, 18, 19, 15] in self.egam)  # "<ext>"
        self.assertTrue([16, 15, 9, 14, 15] in self.egam)  # "<ext>Hello</ext>"
        self.assertTrue([16, 15, 9, 4, 10, 8, 14, 15] in self.egam)  # "<ext>Hello world!</ext>"
        self.assertTrue([16, 15, 9, 4, 10, 8, 14, 15] + [0, 1, 2, 2, 3] in self.egam)  # "<ext>Hello world!</ext>Hello"
        self.assertTrue([0, 1, 2, 2, 3] + [16, 15, 9, 4, 10, 8, 14, 15] in self.egam)  # "Hello<ext>Hello world!</ext>"
        self.assertTrue([0, 1, 2, 2, 3] + [16, 15, 9, 4, 10, 8, 14, 15] + [0, 1, 2, 2, 3] in self.egam)  # "Hello<ext>Hello world!</ext>Hello"

    def test_contains_entering_sequence_invalid(self):
        self.assertFalse([16, 15, 2, 0, 20] in self.egam)  # "<ext>lol"
        self.assertFalse([16, 15, 2, 0, 20, 14, 15, 0, 1, 2, 2, 3] in self.egam)  # "<ext>lol</ext>Hello"
        self.assertFalse([0, 1, 2, 2, 3] + [16, 15, 2, 0, 20, 14, 15] + [0, 1, 2, 2, 3] in self.egam)  # "Hello<ext>lol</ext>Hello"

    def test_get_longest_direct_continuation_token_level(self):
        state = self.sa.get_state_after_span([9, 4])  # "Hello "
        continuation = self.egam.get_longest_direct_continuation_token_level(state)
        self.assertSequenceEqual([10, 8, 14, 15], continuation)

        state = self.sa.get_state_after_span([11])  # "Hel"
        continuation = self.egam.get_longest_direct_continuation_token_level(state)
        self.assertSequenceEqual([12, 4, 10, 8, 14, 15], continuation)


class TestExtractiveGuidanceAutomatonManagerEdgeCases(TestCase):

    def setUp(self):
        self.tokens = [
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b" ", 4),
            (b"w", 5),
            (b"r", 6),
            (b"d", 7),
            (b"!", 8),
            (b"Hello", 9),
            (b"world", 10),
            (b"Hel", 11),
            (b"lo", 12),
            (b"or", 13),
            (b"</ext", 14),
            (b">", 15),
            (b"<ext", 16),
            (b"<", 17),
            (b"x", 18),
            (b"t", 19),
            (b"/", 20),
            (b",", 21),
            (b"Hello, world", 22),
            (b"Hello, Tom", 23),
            (b"\n", 24),
            (b"world\ncont", 25),
            (b"Tom\ncont", 26),
        ]
        self.token_tree = PrefixTree(self.tokens)
        self.sa = SuffixAutomaton(b"Hello world!", ending=b"\n")

        self.init_a = InitAutomaton(b",")
        self.init_a.prepare_for_token_conversion(
            self.token_tree,
            track_direct=True
        )

        self.egam = ExtractiveGuidanceAutomatonManager(
            self.sa,
            self.init_a,
            True,
            False
        )
        self.egam_t = copy.deepcopy(self.egam)
        self.egam_t.token_conversion(
            token_tree=self.token_tree,
            track_direct=True
        )

        self.egam.connect_automata()

    def test_contains_init_in_the_middle_valid(self):
        self.assertTrue(b"," in self.egam)
        self.assertTrue(b"Hello, world" in self.egam)

        self.assertTrue([21] in self.egam_t)
        self.assertTrue([22] in self.egam_t)

    def test_contains_init_in_the_middle_invalid(self):
        self.assertFalse(b"Hello, Tom" in self.egam)
        self.assertFalse([23] in self.egam_t)

    def test_contains_init_at_the_end_valid(self):
        self.assertTrue(b"Hello world!\n" in self.egam)
        self.assertTrue(b"Hello, world\n" in self.egam)
        self.assertTrue(b"Hello, world\n<ext>" in self.egam)
        self.assertTrue(b"Hello, world\ncont" in self.egam)

        self.assertTrue([9, 4, 10, 8, 24] in self.egam_t)
        self.assertTrue([22, 24] in self.egam_t)
        self.assertTrue([22, 24, 16, 15] in self.egam_t)
        self.assertTrue([9, 21, 4, 25] in self.egam_t)

    def test_contains_init_at_the_end_invalid(self):
        self.assertFalse(b"Hello, world\n, Tom" in self.egam)
        self.assertFalse(b"Hello, Tom\ncont" in self.egam)
        self.assertFalse(b"Hello world!\n, Tom" in self.egam)

        self.assertFalse([22, 24, 23] in self.egam_t)
        self.assertFalse([9, 4, 10, 8, 24, 23] in self.egam_t)
        self.assertFalse([9, 21, 4, 26] in self.egam_t)


class TestSuffixAutomatonSingleElement(TestCase):
    """<VIBECODED>Tests for SuffixAutomaton with a single-element input."""

    def test_single_element_contains(self):
        sa = SuffixAutomaton([1])
        self.assertTrue(sa.contains([1]))
        self.assertTrue(sa.contains([]))
        self.assertFalse(sa.contains([2]))
        self.assertFalse(sa.contains([1, 2]))

    def test_single_element_next_tokens(self):
        sa = SuffixAutomaton([1])
        state = sa.get_state_after_span([1])
        self.assertIsNotNone(state)
        self.assertEqual(1, len(state))
        state = next(iter(state))
        next_tokens = sa.next_tokens(state)
        self.assertSetEqual(next_tokens, set())

    def test_single_element_next_tokens_mask(self):
        sa = SuffixAutomaton([1])
        state = sa.get_state_after_span([1])
        self.assertIsNotNone(state)
        self.assertEqual(1, len(state))
        state = next(iter(state))
        next_tokens_mask = sa.next_tokens_mask(state, 256, torch.device('cpu'))
        expected_mask = torch.ones(256, dtype=torch.bool)
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask.unsqueeze(0)))

    def test_single_element_get_longest_direct_continuation(self):
        sa = SuffixAutomaton([1])
        continuation = sa.get_longest_direct_continuation(State(sa, 0))
        self.assertListEqual(continuation, [1])


class TestSuffixAutomatonRepeatedChars(TestCase):
    """<VIBECODED>Tests for SuffixAutomaton with repeated characters."""

    def setUp(self):
        self.sa = SuffixAutomaton([1, 1, 1])

    def test_repeated_contains(self):
        self.assertTrue(self.sa.contains([1]))
        self.assertTrue(self.sa.contains([1, 1]))
        self.assertTrue(self.sa.contains([1, 1, 1]))
        self.assertFalse(self.sa.contains([1, 1, 1, 1]))
        self.assertFalse(self.sa.contains([2]))

    def test_repeated_get_longest_direct_continuation(self):
        state = self.sa.get_state_after_span([1])
        self.assertIsNotNone(state)
        self.assertEqual(1, len(state))
        state = next(iter(state))
        continuation = self.sa.get_longest_direct_continuation(state)
        self.assertListEqual(continuation, [1, 1])

    def test_repeated_next_tokens_from_start(self):
        next_tokens = self.sa.next_tokens(State(self.sa, 0))
        self.assertSetEqual(next_tokens, {1})

    def test_repeated_next_tokens_mask_from_start(self):
        next_tokens_mask = self.sa.next_tokens_mask(State(self.sa, 0), 256, torch.device('cpu'))
        expected_mask = torch.ones(256, dtype=torch.bool)
        expected_mask[1] = False
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask.unsqueeze(0)))


class TestSuffixAutomatonGetStateAfterSpanAdvanced(TestCase):
    """<VIBECODED>Tests for get_state_after_span with allow_early_stopping and explicit state."""

    def setUp(self):
        self.sa = SuffixAutomaton([1, 2, 3, 4, 5])

    def test_allow_early_stopping_full_match(self):
        states = self.sa.get_state_after_span([1, 2, 3], allow_early_stopping=True)
        self.assertIsNotNone(states)
        # all states should be normal State objects (no early stopping tuples)
        for s in states:
            self.assertIsInstance(s, State)

    def test_allow_early_stopping_partial_match(self):
        states = self.sa.get_state_after_span([1, 2, 3, 4, 5, 6], allow_early_stopping=True)
        self.assertIsNotNone(states)
        # should contain early-stopped tuples since 6 doesn't exist
        has_early_stop = any(isinstance(s, tuple) for s in states)
        self.assertTrue(has_early_stop)
        for s in states:
            if isinstance(s, tuple):
                processed, state = s
                self.assertEqual(processed, 5)  # processed 5 tokens (indices 0-4) before failing on 6

    def test_allow_early_stopping_immediate_fail(self):
        states = self.sa.get_state_after_span([99], allow_early_stopping=True)
        # 99 is not a valid transition from start, so we get early-stopped tuples
        self.assertIsNotNone(states)
        has_early_stop = any(isinstance(s, tuple) for s in states)
        self.assertTrue(has_early_stop)
        self.assertEqual(
            next(iter(states)),
            (0, State(self.sa, 0))  # processed 0 tokens, still at start state
        )

    def test_explicit_state_parameter(self):
        # First get to state after [1, 2]
        states_12 = self.sa.get_state_after_span([1, 2])
        self.assertIsNotNone(states_12)
        state_12 = next(iter(states_12))

        # Now continue from that state with [3, 4]
        states_1234 = self.sa.get_state_after_span([3, 4], state=state_12)
        self.assertIsNotNone(states_1234)

        # Compare with direct span [1,2,3,4]
        states_direct = self.sa.get_state_after_span([1, 2, 3, 4])
        self.assertIsNotNone(states_direct)

        self.assertEqual(len(states_1234), len(states_direct))
        for s in states_1234:
            self.assertTrue(
                any(s.node_index == sd.node_index for sd in states_direct),
                msg=f"State {s} not found in direct result"
            )

    def test_explicit_state_invalid(self):
        # Get to state after [1, 2, 3, 4, 5] (end of string)
        states_end = self.sa.get_state_after_span([1, 2, 3, 4, 5])
        self.assertIsNotNone(states_end)
        state_end = next(iter(states_end))

        # From end, no further transition possible
        result = self.sa.get_state_after_span([6], state=state_end)
        self.assertIsNone(result)


class TestSuffixAutomatonIsDirect(TestCase):
    """<VIBECODED>Tests for Automaton.is_direct method."""

    def test_is_direct_single_continuation(self):
        sa = SuffixAutomaton([1, 2, 3])
        # After [1] the only next token is 2
        state = sa.get_state_after_span([1])
        self.assertIsNotNone(state)
        state = next(iter(state))
        self.assertTrue(sa.is_direct(state, 2))
        self.assertFalse(sa.is_direct(state, 3))

    def test_is_direct_multiple_continuations(self):
        sa = SuffixAutomaton([1, 2, 3, 1, 2, 4])
        # After [2] there are two possible next tokens: 3 and 4
        state = sa.get_state_after_span([2])
        self.assertIsNotNone(state)
        state = next(iter(state))
        self.assertFalse(sa.is_direct(state, 3))
        self.assertFalse(sa.is_direct(state, 4))

    def test_is_direct_start_state(self):
        sa = SuffixAutomaton([1, 2, 3])
        # Start state has multiple transitions
        self.assertFalse(sa.is_direct(State(sa, 0), 1))


class TestSuffixAutomatonErrorHandling(TestCase):
    """<VIBECODED>Tests for error-handling guards (RuntimeError/ValueError)."""

    def test_extend_after_add_ending_raises(self):
        sa = SuffixAutomaton([1, 2, 3], ending=[-1])
        with self.assertRaises(RuntimeError):
            sa.extend(4)

    def test_add_ending_twice_raises(self):
        sa = SuffixAutomaton([1, 2, 3], ending=[-1])
        with self.assertRaises(RuntimeError):
            sa.add_ending([-2])

    def test_egam_connect_ending_without_ending_raises(self):
        sa = SuffixAutomaton([1, 2, 3])  # no ending
        init_a = InitAutomaton([10, 11])
        egam = ExtractiveGuidanceAutomatonManager(sa, init_a, connect_ending=True)
        with self.assertRaises(RuntimeError):
            egam.connect_automata()

    def test_egam_connect_ending_without_init_raises(self):
        sa = SuffixAutomaton([1, 2, 3], ending=[-1])
        egam = ExtractiveGuidanceAutomatonManager(sa, init=None, connect_ending=True)
        with self.assertRaises(RuntimeError):
            egam.connect_automata()

    def test_egam_token_conversion_when_already_connected_raises(self):
        sa = SuffixAutomaton(b"abc", ending=b".")
        # manually add "." to the token tree
        token_tree_with_dot = PrefixTree([(b"a", 0), (b"b", 1), (b"c", 2), (b".", 3), (b"<", 4), (b">", 5)])
        init_a = InitAutomaton(b"<>")
        init_a.prepare_for_token_conversion(token_tree_with_dot, track_direct=True)
        egam = ExtractiveGuidanceAutomatonManager(sa, init_a, connect_ending=True, connect_on_init=False)
        egam.token_conversion(token_tree_with_dot, track_direct=True)
        # already connected after token_conversion, calling again should raise
        with self.assertRaises(RuntimeError):
            egam.token_conversion(token_tree_with_dot, track_direct=True)

    def test_init_automaton_prepare_without_new_prefix_and_no_following_raises(self):
        a = InitAutomaton([1, 2, 3])
        token_tree = PrefixTree([(b"a", 0), (b"b", 1)])
        with self.assertRaises(ValueError):
            a.prepare_for_token_conversion(token_tree, new_prefix_at_each_state=False, propagate_following=None)


class TestExtractiveGuidanceAutomatonManagerByteLevelFullCycle(TestCase):
    """<VIBECODED>Tests stepping through the full cycle: init → SA → ending → back to init at byte level."""

    def setUp(self):
        self.sa = SuffixAutomaton(b"Hello world!", ending=b"</ext>")
        self.init_a = InitAutomaton(b"<ext>")
        self.egam = ExtractiveGuidanceAutomatonManager(
            self.sa, self.init_a, True, True
        )

    def test_full_cycle_step_through_init_sa_ending(self):
        state = {self.egam.start_state}

        # Step through init: <ext>
        for ch in b"<ext>":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state)

        # Now we are in the suffix automaton - step through extractive content
        for ch in b"Hello world!":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state)

        # Step through ending: </ext>
        for ch in b"</ext>":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state)

        # After ending, we should be back in init (free mode), can accept anything
        state = self.egam.step(state, ord("Z"))
        self.assertIsNotNone(state)

    def test_full_cycle_double_extraction(self):
        """Test two consecutive extractive regions."""
        state = {self.egam.start_state}

        # First extractive region
        for ch in b"text<ext>Hello</ext>":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state, msg=f"Failed stepping through first region")

        # Free text between
        for ch in b"mid":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state)

        # Second extractive region
        for ch in b"<ext>world</ext>":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state, msg=f"Failed stepping through second region")

    def test_step_into_sa_invalid_content(self):
        state = {self.egam.start_state}

        # Step through init
        for ch in b"<ext>":
            state = self.egam.step(state, ch)
            self.assertIsNotNone(state)

        # Step into SA with invalid content "XYZ" (not a substring of "Hello world!")
        state = self.egam.step(state, ord("X"))
        self.assertIsNone(state)


class TestExtractiveGuidanceAutomatonManagerTokenLevelNextTokens(TestCase):
    """<VIBECODED>Tests for EGAM.next_tokens at token level."""

    def setUp(self):
        self.tokens = [
            (b"H", 0), (b"e", 1), (b"l", 2), (b"o", 3),
            (b" ", 4), (b"w", 5), (b"r", 6), (b"d", 7),
            (b"!", 8), (b"Hello", 9), (b"world", 10),
            (b"Hel", 11), (b"lo", 12), (b"or", 13),
            (b"</ext", 14), (b">", 15), (b"<ext", 16),
            (b"<", 17), (b"x", 18), (b"t", 19), (b"/", 20),
        ]
        self.token_tree = PrefixTree(self.tokens)
        self.sa = SuffixAutomaton(b"Hello world!", ending=b"</ext>")
        self.init_a = InitAutomaton(b"<ext>")
        self.init_a.prepare_for_token_conversion(self.token_tree, track_direct=True)
        self.egam = ExtractiveGuidanceAutomatonManager(
            self.sa, self.init_a, True, False
        )
        self.egam.token_conversion(token_tree=self.token_tree, track_direct=True)

    def test_next_tokens_in_init_state(self):
        # Start state is in init - after token conversion, init has explicit entries for all tokens
        next_tokens = self.egam.next_tokens({State(self.init_a, 0)})
        self.assertIsNone(next_tokens)  # should allow anything, so returns None instead of a set

    def test_next_tokens_mask_in_init_state(self):
        next_tokens_mask = self.egam.next_tokens_mask({State(self.init_a, 0)}, 256, torch.device('cpu'))
        self.assertIsNone(next_tokens_mask)  # should allow anything, so returns None instead of a mask

    def test_next_tokens_in_sa_after_hello(self):
        # Step through init "<ext>" then "Hello" in SA
        state = {self.egam.start_state}
        for token in [16, 15, 9]:  # "<ext", ">", "Hello"
            state = self.egam.step(state, token)
            self.assertIsNotNone(state)

        next_tokens = self.egam.next_tokens(state)
        self.assertIsNotNone(next_tokens)
        # After "Hello" we expect at minimum " " (4) and ending-related tokens
        self.assertIn(4, next_tokens)  # " "

    def test_next_tokens_mask_in_sa_after_hello(self):
        # Step through init "<ext>" then "Hello" in SA
        state = {self.egam.start_state}
        for token in [16, 15, 9]:  # "<ext", ">", "Hello"
            state = self.egam.step(state, token)
            self.assertIsNotNone(state)

        next_tokens_mask = self.egam.next_tokens_mask(state, 256, torch.device('cpu'))
        self.assertIsNotNone(next_tokens_mask)
        expected_mask = torch.ones(256, dtype=torch.bool)
        expected_mask[[4, 14, 17]] = False  # " ", "</ext", "<"
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask.unsqueeze(0)))

    def test_next_tokens_after_ending(self):
        # Step through init + full content + ending
        state = {self.egam.start_state}
        for token in [16, 15, 9, 4, 10, 8, 14, 15]:  # "<ext>Hello world!</ext>"
            state = self.egam.step(state, token)
            self.assertIsNotNone(state)

        # After ending, should be back in init (free mode) with explicit token entries
        next_tokens = self.egam.next_tokens(state)
        self.assertSetEqual(next_tokens, set(range(len(self.tokens))))  # should allow anything

    def test_next_tokens_mask_after_ending(self):
        # Step through init + full content + ending
        state = {self.egam.start_state}
        for token in [16, 15, 9, 4, 10, 8, 14, 15]:  # "<ext>Hello world!</ext>"
            state = self.egam.step(state, token)
            self.assertIsNotNone(state)

        next_tokens_mask = self.egam.next_tokens_mask(state, 256, torch.device('cpu'))
        self.assertIsNone(next_tokens_mask)


class TestExtractiveGuidanceAutomatonManagerNoInit(TestCase):
    """<VIBECODED>Tests for EGAM without init automaton (suffix-only mode)."""

    def setUp(self):
        self.sa = SuffixAutomaton(b"Hello world!")
        self.egam = ExtractiveGuidanceAutomatonManager(self.sa)

    def test_start_state_is_sa(self):
        self.assertEqual(State(self.sa, 0), self.egam.start_state)

    def test_contains_valid(self):
        self.assertTrue(b"Hello" in self.egam)
        self.assertTrue(b"world" in self.egam)
        self.assertTrue(b"Hello world!" in self.egam)
        self.assertTrue(b"lo w" in self.egam)

    def test_contains_invalid(self):
        self.assertFalse(b"Hello world! " in self.egam)
        self.assertFalse(b"xyz" in self.egam)

    def test_next_tokens(self):
        state = self.sa.get_state_after_span(b"Hello")
        self.assertIsNotNone(state)
        next_tokens = self.egam.next_tokens(state)
        self.assertIsNotNone(next_tokens)
        self.assertIn(ord(' '), next_tokens)

    def test_next_tokens_mask(self):
        state = self.sa.get_state_after_span(b"Hello")
        self.assertIsNotNone(state)
        next_tokens_mask = self.egam.next_tokens_mask(state, 256, torch.device('cpu'))
        self.assertIsNotNone(next_tokens_mask)
        expected_mask = torch.ones(256, dtype=torch.bool)
        expected_mask[ord(' ')] = False
        self.assertTrue(torch.equal(next_tokens_mask, expected_mask.unsqueeze(0)))

    def test_step(self):
        state = {self.egam.start_state}
        state = self.egam.step(state, ord('H'))
        self.assertIsNotNone(state)
        state = self.egam.step(state, ord('e'))
        self.assertIsNotNone(state)

    def test_connect_automata_noop(self):
        # connect_automata should be a no-op when init is None
        self.egam.connect_automata()  # should not raise


class TestSuffixAutomatonOnlySpeculativeCandidates(TestCase):
    """<VIBECODED>Tests for SuffixAutomaton.next_tokens with only_speculative_candidates=True."""

    def test_only_speculative_candidates_filters_ending(self):
        sa = SuffixAutomaton([1, 2, 3, 4], ending=[-1])
        # After [4] (end of string), the next tokens should include -1 (ending)
        state = sa.get_state_after_span([4])
        self.assertIsNotNone(state)
        state = next(iter(state))

        all_tokens = sa.next_tokens(state)
        spec_tokens = sa.next_tokens(state, only_speculative_candidates=True)

        # -1 is the ending, so with only_speculative_candidates it should be filtered if there's another branch
        self.assertIn(-1, all_tokens)
        # After [4] there's only -1 as continuation, so both should be equal
        self.assertSetEqual(all_tokens, spec_tokens)

    def test_only_speculative_candidates_with_branching(self):
        sa = SuffixAutomaton([1, 2, 3, 4, 2, 3], ending=[-1])
        # After [4] there are two transitions: non-ending (2) and ending (-1)
        state = sa.get_state_after_span([4])
        self.assertIsNotNone(state)
        state = next(iter(state))

        all_tokens = sa.next_tokens(state)
        self.assertSetEqual(all_tokens, {2, -1})

        spec_tokens = sa.next_tokens(state, only_speculative_candidates=True)
        # When there are 2 branches and one is ending, speculative should filter ending
        self.assertSetEqual(spec_tokens, {2})
        self.assertNotIn(-1, spec_tokens)


class TestInitAutomatonDeepCopy(TestCase):
    """VIBE CODED Test  __deepcopy__ methods of InitAutomaton."""

    def setUp(self):
        self.tokens = [
            (b"H", 0),
            (b"e", 1),
            (b"l", 2),
            (b"o", 3),
            (b"Hello", 4),
            (b"Out", 5),
        ]
        self.token_tree = PrefixTree(self.tokens)

    def _assert_automata_equivalent(self, original: InitAutomaton, restored: InitAutomaton):
        """Assert that two InitAutomaton instances are structurally equivalent but independent."""
        self.assertIsNot(original, restored)
        self.assertEqual(list(original.init_seq), list(restored.init_seq))
        self.assertEqual(original.prepared_for_token_conversion, restored.prepared_for_token_conversion)
        self.assertEqual(len(original.nodes), len(restored.nodes))

        for i, (orig_node, rest_node) in enumerate(zip(original.nodes, restored.nodes)):
            for key in ('next', 'next_token'):
                if key in orig_node:
                    self.assertEqual(type(orig_node[key]), type(rest_node[key]))
                    self.assertIn(key, rest_node, msg=f"Node {i} missing key '{key}'")
                    self.assertEqual(set(orig_node[key].keys()), set(rest_node[key].keys()),
                                     msg=f"Node {i} key '{key}' has different transition keys")
                    for token_key in orig_node[key]:
                        orig_states = orig_node[key][token_key]
                        rest_states = rest_node[key][token_key]
                        self.assertEqual(len(orig_states), len(rest_states),
                                         msg=f"Node {i} key '{key}' token '{token_key}' has different number of states")
                        orig_indices = {s.node_index for s in orig_states}
                        rest_indices = {s.node_index for s in rest_states}
                        self.assertEqual(orig_indices, rest_indices,
                                         msg=f"Node {i} key '{key}' token '{token_key}' has different state indices")
                        # States in restored should reference the restored automaton
                        for s in rest_states:
                            self.assertIs(s.automaton, restored)

            if 'direct_token' in orig_node:
                self.assertEqual(type(orig_node['direct_token']), type(rest_node['direct_token']))
                self.assertIn('direct_token', rest_node)
                self.assertEqual(orig_node['direct_token'], rest_node['direct_token'])

            if 'following' in orig_node:
                self.assertEqual(type(orig_node['following']), type(rest_node['following']))
                self.assertIn('following', rest_node)
                self.assertEqual(len(orig_node['following']), len(rest_node['following']),
                                 msg=f"Node {i} has different number of following entries")
                for orig_follow, rest_follow in zip(orig_node['following'], rest_node['following']):
                    self.assertEqual(len(orig_follow), len(rest_follow),
                                     msg=f"Node {i} following entry has different structure")
                    if len(orig_follow) == 3:
                        orig_token_node, orig_next_state, orig_is_direct = orig_follow
                        rest_token_node, rest_next_state, rest_is_direct = rest_follow
                    else:
                        orig_token_node, orig_next_state = orig_follow
                        rest_token_node, rest_next_state = rest_follow
                        orig_is_direct = rest_is_direct = None

                    self.assertEqual(orig_token_node, rest_token_node,
                                     msg=f"Node {i} following token node has different token_id")
                    self.assertEqual(orig_is_direct, rest_is_direct,
                                     msg=f"Node {i} following entry has different is_direct")
                    # Next states should reference the respective automata
                    self.assertIs(orig_next_state.automaton, original)
                    self.assertIs(rest_next_state.automaton, restored)
                    self.assertEqual(orig_next_state.node_index, rest_next_state.node_index,
                                     msg=f"Node {i} following entry has different next state index")

    def test_deepcopy_basic(self):
        """Test __deepcopy__ of a basic InitAutomaton."""
        a = InitAutomaton([ord(c) for c in "Hello"])
        copied = copy.deepcopy(a)
        self._assert_automata_equivalent(a, copied)

    def test_deepcopy_after_token_conversion(self):
        """Test __deepcopy__ after prepare_for_token_conversion."""
        a = InitAutomaton(b"Hello")
        a.prepare_for_token_conversion(self.token_tree, track_direct=True)
        copied = copy.deepcopy(a)
        self._assert_automata_equivalent(a, copied)
        self.assertTrue(copied.prepared_for_token_conversion)

    def test_deepcopy_produces_independent_copy(self):
        """Verify that modifying the deep-copied automaton does not affect the original."""
        a = InitAutomaton(b"Hello")
        a.prepare_for_token_conversion(self.token_tree, track_direct=True)
        copied = copy.deepcopy(a)

        # Mutate the copy
        copied.nodes[0]['next'][None] = set()

        # Original should be unaffected
        self.assertTrue(len(a.nodes[0]['next'][None]) > 0)

    def test_deepcopy_get_state_after_span(self):
        """Verify that get_state_after_span works the same on original and deepcopy."""
        a = InitAutomaton(b"Hello")
        a.token_conversion(self.token_tree, track_direct=True)
        copied = copy.deepcopy(a)

        for span in ([0], [1], [4], [0, 1, 2, 2, 3]):
            orig_states = a.get_state_after_span(span)
            copy_states = copied.get_state_after_span(span)
            orig_indices = {s.node_index for s in orig_states}
            copy_indices = {s.node_index for s in copy_states}
            self.assertEqual(orig_indices, copy_indices, msg=f"Different states for span {span}")


