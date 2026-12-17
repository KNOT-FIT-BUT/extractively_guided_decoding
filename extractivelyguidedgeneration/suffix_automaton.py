import dataclasses
import math
from abc import abstractmethod
from collections import deque
from typing import Iterable, Sequence, Generator, MutableMapping

import torch

from extractivelyguidedgeneration.prefix_tree import PrefixTree, PrefixTreeNode


@dataclasses.dataclass(frozen=True)
class State:
    automaton: 'Automaton'
    node_index: int

    @property
    def node(self):
        return self.automaton.nodes[self.node_index]


class TransitionDict(MutableMapping):
    """
    A dictionary-like class for efficiently storing transitions in InitAutomaton.

    In InitAutomaton, after token conversion, almost all tokens in the vocabulary transition
    to the start state. Instead of storing all ``vocab_size`` entries, this class stores:

    * ``default_value`` – the transition value for the majority of tokens (typically ``{State(automaton, 0)}``,
      i.e. the start state).
    * ``non_default`` – a regular dict of token → value for tokens whose transition differs from the default.
    * ``no_transition`` – a set of tokens that explicitly have **no** transition (overriding the default).

    The class behaves like a immutable ``dict`` (implements :class:`~collections.abc.MutableMapping`),
    so it is a drop-in replacement in every place that accesses ``node['next']``.
    """

    __slots__ = ("default_value", "non_default", "no_transition", "vocabulary_size")

    def __init__(self, default_value: set[State], non_default: dict[int, set[State]], no_transition: set[int], vocabulary_size: int):
        """
        :param default_value: The transition value for the majority of tokens.
        :param non_default: A regular dict of token → value for tokens whose transition differs from the default.
        :param no_transition: A set of tokens that explicitly have **no** transition (overriding the default).
        :param vocabulary_size: The total size of the vocabulary (number of possible tokens).
        """
        self.default_value = default_value
        self.non_default = non_default
        self.no_transition = no_transition
        self.vocabulary_size = vocabulary_size

    def __getitem__(self, key):
        if key is None and len(self.no_transition) > 0:
            # none is check for any transition
            raise KeyError(key)

        if key in self.non_default:
            return self.non_default[key]

        if key in self.no_transition:
            raise KeyError(key)

        return self.default_value

    def __setitem__(self, key, value):
        self.non_default[key] = value
        self.no_transition.discard(key)

    def __delitem__(self, key):
        if key in self.no_transition:
            raise KeyError(key)
        if key in self.non_default:
            del self.non_default[key]
        else:
            self.no_transition.add(key)

    def __contains__(self, key):
        if key is None and len(self.no_transition) > 0:
            # none is check for any transition
            return False

        if key in self.no_transition:
            return False

        return True  # either in non_default or covered by the default

    def __iter__(self):
        yield from self.keys()

    def __len__(self):
        return self.vocabulary_size - len(self.no_transition)

    def __repr__(self):
        return (
            f"TransitionDict(default_value={self.default_value!r}, "
            f"non_default={self.non_default!r}, "
            f"no_transition={self.no_transition!r}, "
            f"vocabulary_size={self.vocabulary_size!r})"
        )

    def __eq__(self, other):
        if isinstance(other, TransitionDict):
            return (
                self.default_value == other.default_value
                and self.non_default == other.non_default
                and self.no_transition == other.no_transition
                and self.vocabulary_size == other.vocabulary_size
            )
        elif isinstance(other, dict):
            # Compare with a regular dict by checking each key-value pair
            if len(other) != len(self):
                return False

            for key in other:
                try:
                    if self[key] != other[key]:
                        return False
                except KeyError:
                    return False

            return True

        return False

    def keys(self):
        """Yield ``None`` (the default / wildcard key) followed by all explicitly stored non-default token keys."""
        return _TransitionDictKeysView(self)

    def items(self):
        """Yield ``(None, default_value)`` followed by all explicitly stored ``(token, value)`` pairs."""
        return _TransitionDictItemsView(self)

    def values(self):
        """Yield ``default_value`` followed by all explicitly stored non-default values."""
        return _TransitionDictValuesView(self)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class _TransitionDictKeysView:
    """Keys view for :class:`TransitionDict`."""

    __slots__ = ("_td",)

    def __init__(self, td: TransitionDict):
        self._td = td

    def __iter__(self):
        yield from (k for k in range(self._td.vocabulary_size) if k not in self._td.no_transition)

    def __contains__(self, key):
        return key in self._td

    def __len__(self):
        return len(self._td)


class _TransitionDictItemsView:
    """Items view for :class:`TransitionDict`."""

    __slots__ = ("_td",)

    def __init__(self, td: TransitionDict):
        self._td = td

    def __iter__(self):
        for i in range(self._td.vocabulary_size):
            if i in self._td.no_transition:
                continue
            elif i in self._td.non_default:
                yield i, self._td.non_default[i]
            else:
                yield i, self._td.default_value

    def __contains__(self, item):
        key, value = item
        try:
            return self._td[key] == value
        except KeyError:
            return False

    def __len__(self):
        return len(self._td)


class _TransitionDictValuesView:
    """Values view for :class:`TransitionDict`."""

    __slots__ = ("_td",)

    def __init__(self, td: TransitionDict):
        self._td = td

    def __iter__(self):
        for i in range(self._td.vocabulary_size):
            if i in self._td.no_transition:
                continue
            elif i in self._td.non_default:
                yield self._td.non_default[i]
            else:
                yield self._td.default_value

    def __len__(self):
        return len(self._td)


class Automaton:
    """
    Base class for automata.
    """

    def __init__(self):
        self.nodes = {}
        self.prepared_for_token_conversion = False

    @property
    def start_state(self) -> State:
        """
        Get the starting state of automaton.

        :return: The starting state of the automaton.
        """
        return State(self, 0)

    @classmethod
    def step(cls, state: State, token: int) -> set[State] | None:
        """
        Step from the given state using the given token.

        :param state: The current state index in the Suffix Automaton.
        :param token: The token to use for the transition.
        :return: The next state after the transition, or None if there is no transition.
        """

        trans = state.automaton.nodes[state.node_index]['next']

        if token in trans:
            return trans[token]

        if None in trans:
            return trans[None]

        return None

    def next_tokens(self, state: State, only_speculative_candidates: bool = False) -> set[int] | None:
        """
        Get the set of possible next tokens from the given state.

        :param state: The current state index in the Suffix Automaton.
        :param only_speculative_candidates: If True, it will only return tokens that are speculative candidates.
            The default implementation is to return all tokens.
        :return: Set of possible next tokens, or None if there are no constraints on the next token.
        """
        next_dict = state.automaton.nodes[state.node_index]['next']

        if isinstance(next_dict, TransitionDict):
            if len(next_dict.no_transition) == 0:
                return None
        else:
            if None in state.automaton.nodes[state.node_index]['next']:
                return None  # accept any token

        return set(next_dict.keys())

    def next_tokens_mask(self, state: State, vocabulary_size: int, device: torch.device) -> torch.LongTensor | None:
        """
        Get a boolean mask of possible next tokens from the given state.

        :param state: The current state index in the Suffix Automaton.
        :param vocabulary_size: The total size of the vocabulary (number of possible tokens).
        :param device: The device to create the mask on.
        :return: A boolean mask with ones on places that are supposed to be masked, or None if there are no constraints on the next token.
        """

        next_dict = state.automaton.nodes[state.node_index]['next']

        if isinstance(next_dict, TransitionDict):
            # almost every token is allowed, so it is more efficient to create a mask of disallowed tokens, which are explicitly stored in no_transition
            if len(next_dict.no_transition) == 0:
                return None
            mask = torch.zeros(vocabulary_size, dtype=torch.bool, device=device)
            should_mask = torch.tensor(list(next_dict.no_transition), device=device, dtype=torch.long)
            mask[should_mask] = True

        else:
            if None in next_dict:
                return None  # accept any token
            mask = torch.ones(vocabulary_size, dtype=torch.bool, device=device)
            allowed_tokens = next_dict.keys()
            should_unmask = torch.tensor(list(allowed_tokens), device=device, dtype=torch.long)
            mask[should_unmask] = False

        return mask.unsqueeze(0)  # add batch dimension

    def contains(self, span: Iterable[int]) -> bool:
        """
        Check if the given span is contained in the Suffix Automaton.

        :param span: Iterable of tokens to check.
        :return: True if the span is contained, False otherwise.
        """
        states = [State(self, 0)]   # potentially Non-deterministic

        for t in span:
            new_states = []
            for state in states:
                state = self.step(state, t)
                if state is not None:
                    new_states.extend(state)
            if not new_states:
                return False
            states = new_states

        return True

    def get_state_after_span(self, span: Iterable[int], state: State = None, allow_early_stopping: bool = False) -> set[
                                                                                                                        State |
                                                                                                                        tuple[
                                                                                                                            int, State]] | None:
        """
        Get the state index after processing the given span.

        :param span: Iterable of tokens to process.
        :param state: The starting state in the Init Automaton.
        :param allow_early_stopping: If True, allows returning the last valid state even if the entire span is not processed.
        :return: State after processing the span, or None if the span is not contained.
            if allow_early_stopping is True, it returns a tuple (processed, state), where processed is number of tokens from the span that were processed before stopping
        """
        if state is None:
            states = {State(self, 0)}
        else:
            states = {state}

        early_stopped = set()
        for i, t in enumerate(span):
            states_after = set()
            for state in states:
                after = self.step(state, t)
                if after is not None:
                    states_after.update(after)
                elif allow_early_stopping:
                    early_stopped.add((i, state))

            if not states_after:
                return early_stopped if allow_early_stopping else None
            states = states_after

        states.update(early_stopped)
        return states

    def is_direct(self, state: State, token: int) -> bool:
        """
        Check if the transition from the given state is direct, meaning that there is exactly one possible next token for speculation.

        :param state: The state to check.
        :param token: The token to check the transition for.
        :return: True if the transition is direct, False otherwise.
        """
        next_tokens = self.next_tokens(state, only_speculative_candidates=True)
        return len(next_tokens) == 1 and token in next_tokens

    @abstractmethod
    def topological_sort(self) -> list[State]:
        """
        Perform a topological sort of the states in the Init Automaton

        :return: A list of states in topological order.
        """
        ...

    def prepare_for_token_conversion(self, token_tree: PrefixTree,
                                     track_direct: bool = False,
                                     propagate_following: Sequence[tuple] | None = None,
                                     new_prefix_at_each_state: bool = True):
        """
        Prepares this automaton for token conversion. Converted Automaton will have token transitions instead of byte transitions.

        WARNING: This method assumes that the original Automaton was built with byte tokens.

        :param token_tree: PrefixTree mapping bytes to tokens.
        :param track_direct: Whether to track direct token transitions.
        :param propagate_following: A sequence of prefixes to propagate to the starting state, so they will be propagated to all states.
            The finished are not resolved for the starting state, but they will be resolved for all subsequent states.
        :param new_prefix_at_each_state: Whether to create a new prefix for each state.
            It is allowing to have at each state transitions with new tokens.
        """

        nodes = self.nodes
        token_tree_root = token_tree.root

        for state in self.topological_sort():
            state_idx = state.node_index
            current_node = nodes[state_idx]

            following = current_node.setdefault('following', [])

            if new_prefix_at_each_state:
                if track_direct:
                    # followed prefix, and node when it was firstly created, is direct
                    following.append((token_tree_root, state, True))
                else:
                    following.append((token_tree_root, state))

            # transition with finished tokens
            for t in following:
                prefix = t[0]
                finished_tokens = prefix.finished

                if not finished_tokens:
                    continue

                orig_node_state = t[1]
                orig_node = orig_node_state.automaton.nodes[orig_node_state.node_index]

                next_tokens = orig_node.setdefault('next_token', {})

                for finished_token in finished_tokens:

                    if finished_token in next_tokens:
                        # potentially non-deterministic transition, we need to add the new state to the set of next states
                        next_tokens[finished_token].add(state)
                    else:
                        next_tokens[finished_token] = {state}

                    if track_direct:
                        direct_mark = t[2]
                        if direct_mark and (
                                "direct_token" not in orig_node or orig_node["direct_token"][0] < prefix.length):
                            orig_node['direct_token'] = (prefix.length, finished_token)

            # propagate following prefixes to children

            if state_idx == 0 and propagate_following:
                # add following prefixes from other automata to starting state, so they will be propagated to all states
                following.extend(propagate_following)

            next_transitions = current_node.get('next', {})
            if not next_transitions or not following:
                continue

            direct_cache = {}

            for f in following:
                prefix = f[0]
                # FAST INTERSECTION: Find common bytes instantly using dictionary view intersection
                common_bytes = prefix.children.keys() & next_transitions.keys()

                for byte in common_bytes:
                    next_prefix = prefix.children[byte]
                    next_states = next_transitions[byte]
                    orig_node_state = f[1]

                    if track_direct:
                        if byte not in direct_cache:
                            direct_cache[byte] = self.is_direct(state, byte)

                        is_direct = direct_cache[byte]
                        direct_mark = f[2]
                        follow_x = (next_prefix, orig_node_state, direct_mark and is_direct)
                    else:
                        follow_x = (next_prefix, orig_node_state)

                    for next_state in next_states:
                        nodes[next_state.node_index].setdefault('following', []).append(follow_x)

        self.prepared_for_token_conversion = True

    def get_longest_direct_continuation(self, state: State) -> list[int]:
        """
        Get the longest direct continuation from the given state.

        If there are two branches and one of them is ending sequence the ending sequence is not considered

        :param state: The current state in the Suffix Automaton.
        :return: List of tokens representing the longest direct continuation.
            Direct continuation means that at each step there is exactly one possible next token.
        """
        return []

    def get_longest_direct_continuation_token_level(self, state: State, max_len: int = math.inf) -> list[int]:
        """
        Get the longest direct continuation from the given state for token level automaton.
        It needs to have 'direct_token' field in nodes, which is set during token conversion.

        If there are two branches and one of them is ending sequence the ending sequence is not considered

        :param state: The current state index in the Suffix Automaton.
        :param max_len: Maximum length of the continuation to return.
        :return: List of tokens representing the longest direct continuation.
            Direct continuation means that at each step there is exactly one possible next token.
        """
        return []

    def clear_following(self):
        """
        Clear the following prefixes from all states. This is useful after token conversion, as the following prefixes are only needed for token conversion.
        """
        for node in self.nodes:
            if 'following' in node:
                del node['following']

    def token_conversion_of_prepared_automaton(self):
        """
        Convert the automaton to use token transitions instead of byte transitions.

        This method should be called after prepare_for_token_conversion, and it will convert the automaton to use token transitions instead of byte transitions.
        """
        for node in self.nodes:
            if "next_token" in node:
                node['next'] = node['next_token']
                del node['next_token']
            else:
                node['next'] = {}

            if 'following' in node:
                del node['following']

    def token_conversion(self, token_tree: PrefixTree, track_direct: bool = False,
                         propagate_following: Sequence[tuple] | None = None):
        """
        Converts Automaton that instead of byte transition uses token transitions.

        WARNING: This method assumes that the original Automaton was built with byte tokens.

        :param token_tree: PrefixTree mapping bytes to tokens.
        :param track_direct: Whether to track direct token transitions.
        :param propagate_following: A sequence of prefixes to propagate to the starting state, so they will be propagated to all states.
        """
        self.prepare_for_token_conversion(token_tree, track_direct, propagate_following)
        self.token_conversion_of_prepared_automaton()


class InitAutomaton(Automaton):
    """
    Suits for initialization phase of Suffix Automaton.
    When we need to firstly get occurrence of given sequence before we can proceed with normal Suffix Automaton.

    This automaton accepts any other sequence and tracks whether the init sequence is met.
    """

    def __init__(self, s: Iterable[int]):
        """
        :param s: Iterable of tokens representing the sequence to track.
        """
        super().__init__()
        self.init_seq = s if isinstance(s, bytes) else list(s)
        if len(self.init_seq) < 1:
            raise ValueError("The init sequence must be non-empty.")

        self.nodes = []
        for i, t in enumerate(s):
            self.nodes.append({
                'next': {
                    t: {State(self, i + 1)},
                    self.init_seq[0]: {State(self, 1)},  # shifting to first init state, e.g. <<ext
                    None: {State(self, 0)},  # accept any other token before the sequence is met
                }
            })

        self.nodes.append({'next': {}})  # this is the last state that represents entering suffix automaton

    def __deepcopy__(self, memo):
        """
        Custom deep copy implementation that is significantly faster than the default copy.deepcopy().

        The default deepcopy is slow because State objects hold a reference back to the automaton,
        causing recursive copying of the entire structure through the memo dictionary.

        This implementation directly reconstructs the nodes with new State objects pointing to the new automaton,
        avoiding the overhead of generic deep copy machinery.
        """
        new_automaton = InitAutomaton.__new__(InitAutomaton)
        memo[id(self)] = new_automaton

        # init_seq is a list of ints or bytes - both are effectively immutable for our use
        new_automaton.init_seq = self.init_seq if isinstance(self.init_seq, bytes) else self.init_seq.copy()
        new_automaton.prepared_for_token_conversion = self.prepared_for_token_conversion

        new_automaton.nodes = []
        for node in self.nodes:
            new_node = {}
            for key, value in node.items():
                if key in ('next', 'next_token'):
                    if isinstance(value, TransitionDict):
                        # Reconstruct the TransitionDict with new State objects
                        new_node[key] = TransitionDict(
                            default_value={State(new_automaton, s.node_index) for s in value.default_value},
                            non_default={k: {State(new_automaton, s.node_index) for s in v} for k, v in value.non_default.items()},
                            no_transition=set(value.no_transition),
                            vocabulary_size=value.vocabulary_size
                        )
                    else:
                        new_node[key] = {
                            k: {State(new_automaton, s.node_index) for s in v}
                            for k, v in value.items()
                        }

                elif key == 'direct_token':
                    new_node[key] = value  # tuple of (int, int) - immutable
                elif key == 'following':
                    # following is a list of tuples (prefix, orig_node_state, direct_mark) or (prefix, orig_node_state)
                    new_node[key] = [
                        (f[0], State(new_automaton, f[1].node_index), f[2]) if len(f) == 3 else (f[0], State(new_automaton, f[1].node_index))
                        for f in value
                    ]
                else:
                    new_node[key] = value
            new_automaton.nodes.append(new_node)

        return new_automaton
    def topological_sort(self) -> list[State]:
        """
        Perform a topological sort of the states in the Init Automaton

        Complexity: O(n), where n is the number of states in the automaton.

        :return: A list of states in topological order.
        """
        return [State(self, i) for i in range(len(self.nodes))]

    def prepare_for_token_conversion_init_old(self, token_tree: PrefixTree,
                                              vocabulary: Sequence[bytes], track_direct: bool = False,
                                              propagate_following: Sequence[tuple] | None = None,
                                              new_prefix_at_each_state: bool = True):
        """
        Create a new Suffix Automaton that instead of byte transition uses token transitions.

        WARNING: This method assumes that the original Suffix Automaton was built with byte tokens.
        WARNING: It expects the ending is not used in the original automaton.

        How it works:
            It reuses the prepare_for_token_conversion from parent class.
            However, the parent method expect DAG. Which is not the case for InitAutomaton, as it has a cycle on the first state.
            We thus pre-prepare all candidate tokens with transitions from the first state, and we pass them to this method
            as propagate_following, so they will be propagated to all states. Before, that we also remove the cycle on the first state, so we can process it as DAG.

        :param token_tree: PrefixTree mapping bytes to tokens.
        :param vocabulary: A list of token sequences representing the whole vocabulary.
        :param track_direct: Whether to track direct token transitions.
        :param propagate_following: A sequence of prefixes to propagate to the starting state, so they will be propagated to all states.
        :param new_prefix_at_each_state: Whether to create a new prefix for each state.
            WARNING if None it will even omit creating token prefixes passing the first state loop.
        """

        if not new_prefix_at_each_state and propagate_following is None:
            raise ValueError(
                "The new_prefix_at_each_state is set to False, but propagate_following is not provided. This will lead to not creating token prefixes at all, which is probably not intended. Please provide propagate_following or set new_prefix_at_each_state to True.")

        propagate_following = [] if propagate_following is None else list(propagate_following)

        if new_prefix_at_each_state:
            for token, token_seq in enumerate(vocabulary):

                # it is implemented as a loop, because due to the cycle nature of the init automaton, we might have multiple enterings of the init sequence inside a token
                # e.g.:
                #   init seq: <ext>
                #   token: <ex<ext>
                while (first_occurrence := token_seq.find(self.init_seq[0])) > 0:
                    # we just want partially matching tokens, that can potentially lead to the init sequence,
                    # as the others will be processed in the normal way, thus we skip the tokens that start with init sequence
                    if self.init_seq in token_seq[:first_occurrence]:
                        # the token contains the init sequence in the prefix, thus it will be processed in the normal way, we can skip it
                        # e.g.:
                        #   init seq: <ext>
                        #   token: a<ext><ext>
                        break

                    prefix = token_seq[:first_occurrence]
                    tree_node = token_tree.get_node(prefix)
                    if tree_node is not None:
                        raise RuntimeError(
                            "The vocabulary contains a token that has a prefix that is not in the token tree, which is unexpected. Please check the vocabulary and the token tree.")

                    if track_direct:
                        follow = (tree_node, State(self, 0),
                                  True)  # followed prefix, and node when it was firstly created, is direct
                    else:
                        follow = (tree_node, State(self, 0))

                    propagate_following.append(follow)

        # remove the cycles so we can process it as DAG
        for node in self.nodes:
            if None in node['next']:
                del node['next'][None]

        self.prepare_for_token_conversion(self, token_tree, track_direct=track_direct,
                                          propagate_following=propagate_following,
                                          new_prefix_at_each_state=new_prefix_at_each_state)

        # add the cycles back
        for node in self.nodes[
            :-1]:  # the last state should not have the cycle, as it is the entry point to the suffix automaton
            node['next'][None] = State(self, 0)

    def next_prefixes(self, state: State, prefix: PrefixTreeNode) -> Generator[
        tuple[bool, State, PrefixTreeNode], None, None]:
        """
        Get the next prefixes from the given state and prefix.

        :param state: The current state in the automaton.
        :param prefix: The current prefix.
        :return: A generator of tuples (is_direct, next_state, next_prefix), where is_direct is a boolean indicating whether the transition is direct, next_state is the resulting state after the transition, and next_prefix is the resulting prefix after the transition.
        """
        for byte, next_prefix in prefix.children.items():
            if byte not in state.automaton.nodes[state.node_index]['next']:
                byte = None
            if byte not in state.automaton.nodes[state.node_index]['next']:
                continue

            next_state = state.automaton.nodes[state.node_index]['next'][byte]
            assert len(next_state) == 1, "Non-deterministic transitions are not supported in next_prefixes method."
            next_state = next(iter(next_state))
            is_direct = None not in state.automaton.nodes[state.node_index]['next']
            is_direct = is_direct and len(state.automaton.nodes[state.node_index]['next']) == 1
            yield is_direct, next_state, next_prefix

    def propagate(self, state: State, prefix: PrefixTreeNode, orig_state: State, track_direct: bool = False) -> Generator[
        tuple[int, bool, State], None, None]:
        """
        Propagate the given prefix from the given state. It means that it will yield all finished tokens in subsequent
        transitions.
        It also saves all prefixes to the following of the last node

        :param state: The current state in the automaton.
        :param prefix: The prefix to propagate.
        :param orig_state: The original state from which the propagation started, it is used for saving the following prefixes to the last node.
        :param track_direct: Whether to track direct token transitions.
            This is just for saving following prefixes to the last node, the generator will always return is_direct
        :return: Generator of tuples (token, is_direct, next_state), where is_direct is a boolean indicating whether the transition is direct, and next_state is the resulting state after propagation.
        """

        proc = deque()

        # fill
        proc.extend(self.next_prefixes(state, prefix))

        while proc:
            is_direct, state, prefix = proc.popleft()

            if state.node_index == len(self.nodes) - 1:
                # we reached the entry point to the suffix automaton, we need to save the prefix to the following of this node, so it will be propagated to all states in the suffix automaton
                if "following" not in state.automaton.nodes[state.node_index]:
                    state.automaton.nodes[state.node_index]['following'] = []
                if track_direct:
                    follow_x = (prefix, orig_state, is_direct)  # followed prefix, and node when it was firstly created, is direct
                else:
                    follow_x = (prefix, orig_state)

                state.automaton.nodes[state.node_index]['following'].append(follow_x)

            for finished_token in prefix.finished:
                yield finished_token, is_direct, state

            proc.extend(self.next_prefixes(state, prefix))

    def prepare_from_propagation(self, state: State, propagate_following: Sequence[tuple], track_direct: bool = False):
        """
        Prepare the automaton from the given propagation.
        It means that it will propagate all given prefixes and save the resulting transitions to the automaton.

        :param state: The current state in the automaton.
        :param propagate_following: A sequence of prefixes to propagate, each element should be a tuple (prefix, original_node_state, direct_mark)
        :param track_direct: Whether to track direct token transitions.
        """
        for p in propagate_following:
            if track_direct:
                prefix, orig_node_state, direct_mark = p
            else:
                prefix, orig_node_state = p

            for finished_token, is_direct, next_sate in self.propagate(state, prefix, orig_node_state, track_direct=track_direct):
                """
                if orig_node_state.automaton == self and next_sate.automaton == self and next_sate.node_index == 0:
                    # no need to save this transition we catch all by default
                    continue
                """

                if "next_token" not in orig_node_state.automaton.nodes[orig_node_state.node_index]:
                    orig_node_state.automaton.nodes[orig_node_state.node_index]['next_token'] = {}

                if finished_token in orig_node_state.automaton.nodes[orig_node_state.node_index]['next_token']:
                    # potentially non-deterministic transition, we need to add the new state to the set of next states
                    orig_node_state.automaton.nodes[orig_node_state.node_index]['next_token'][finished_token].add(next_sate)
                else:
                    orig_node_state.automaton.nodes[orig_node_state.node_index]['next_token'][finished_token] = {next_sate}

                if track_direct:
                    direct_mark = direct_mark and is_direct
                    if direct_mark and (
                            "direct_token" not in orig_node_state.automaton.nodes[orig_node_state.node_index] or
                            orig_node_state.automaton.nodes[orig_node_state.node_index]["direct_token"][
                                0] < prefix.length):
                        orig_node_state.automaton.nodes[orig_node_state.node_index]['direct_token'] = (prefix.length,
                                                                                                       finished_token)

    def shrink_next_token(self, vocab_size: int):
        """
        After preparation for token conversion, the dictionary of next tokens can be quite large.
        This method converts it to a more efficient TransitionDict which stores transition more efficiently.

        :param vocab_size: The size of the vocabulary, i.e. the number of tokens. Is used to determine which tokens do not have a specific transition and thus should be added to the None transition.
        """
        default_value = {State(self, 0)}
        for i, node in enumerate(self.nodes[:-1]):  # the last state should not have the cycle, as it is the entry point to the suffix automaton
            if "next_token" in node:
                non_default = {}
                no_transition = set()
                next_tokens = node["next_token"]
                if len(next_tokens) < vocab_size:
                    for v_i in range(vocab_size):
                        if v_i not in next_tokens:
                            no_transition.add(v_i)

                for token, value in next_tokens.items():
                    if value != default_value:
                        non_default[token] = value

                node["next_token"] = TransitionDict(frozenset({State(self, 0)}),  # we want to pass new set
                                                    non_default, no_transition, vocab_size)

    def prepare_for_token_conversion(self, token_tree: PrefixTree, track_direct: bool = False,
                                          propagate_following: Sequence[tuple] | None = None,
                                          new_prefix_at_each_state: bool = True):
        """
        Create a new Suffix Automaton that instead of byte transition uses token transitions.

        WARNING: This method assumes that the original automaton was built with byte tokens.
        WARNING: Always creates None transitions for all nodes, but the last.

        :param token_tree: PrefixTree mapping bytes to tokens.
        :param track_direct: Whether to track direct token transitions.
        :param propagate_following: A sequence of prefixes to propagate to the starting state, so they will be propagated to all states.
            tuple should be (prefix, original_node_state, direct_mark), the direct mark is voluntary
        :param new_prefix_at_each_state: Whether to create a new prefix for each state.
            WARNING if False it will even omit creating token prefixes passing the first state loop.
        """

        if not new_prefix_at_each_state and propagate_following is None:
            raise ValueError(
                "The new_prefix_at_each_state is set to False, but propagate_following is not provided. This will lead to not creating token prefixes at all, which is probably not intended. Please provide propagate_following or set new_prefix_at_each_state to True.")
        if propagate_following is not None:
            self.prepare_from_propagation(State(self, 0), propagate_following, track_direct)

        if new_prefix_at_each_state:
            for node_index in range(len(self.nodes) - 1):  # we skip the last state, as it is the entry point to the suffix automaton
                if track_direct:
                    follow_x = (token_tree.root, State(self, node_index), True)  # followed prefix, and node when it was firstly created, is direct
                else:
                    follow_x = (token_tree.root, State(self, node_index))
                self.prepare_from_propagation(State(self, node_index), [follow_x], track_direct)

            self.shrink_next_token(token_tree.token_count)

        self.prepared_for_token_conversion = True


class SuffixAutomaton(Automaton):
    """
    Suffix Automaton implementation.
    See https://cp-algorithms.com/string/suffix-automaton.html for details.
    """

    def __init__(self, s: Iterable[int], ending: Iterable[int] | None = None):
        """
        Initialize the Suffix Automaton with the given string.

        :param s: Iterable of tokens (e.g., list of integers).
        :param ending: Optional token(s) to use as an end marker. If provided, the automaton will be built in order to
                          recognize substrings that end with this token.
        """
        super().__init__()

        self.ending = None
        self.last = 0
        self.first_ending_state = None

        # len: length of longest substring in state
        # link: suffix link to the longest proper suffix that is in a different class
        # next: transitions
        self.nodes = [{'len': 0, 'link': -1, 'next': {}}]
        for t in s:
            self.extend(t)

        self.last_before_ending, self.ending = None, None
        if ending is not None:
            self.add_ending(ending)

    def add_ending(self, ending: Iterable[int]):
        """
        Add an end marker token to the Suffix Automaton.

        :param ending: The token(s) to use as an end marker.
        """
        ending = list(ending)

        if self.ending is not None:
            raise RuntimeError("Ending sequence is already set.")

        self.last_before_ending = self.last
        self.first_ending_state = len(self.nodes)

        for t in ending:
            self.nodes.append(
                {'len': self.nodes[self.last]['len'] + 1, 'link': 0, 'next': {}}
                # the length is updated, because of topological sort
            )
            self.nodes[self.last]['next'][t] = {State(self, len(self.nodes) - 1)}
            self.last = len(self.nodes) - 1

        # add transitions to ending state from all states
        for state in range(self.last_before_ending + 1):
            if ending[0] not in self.nodes[state]['next']:
                self.nodes[state]['next'][ending[0]] = {State(self, self.first_ending_state)}
            else:
                # potentially non-deterministic transition, we need to add the new ending state to the set of next states
                #   this will also be called for the last one before ending, as we already added the transition, but it
                #   will not cause the non-determinism
                self.nodes[state]['next'][ending[0]].add(State(self, self.first_ending_state))

        self.ending = ending

    def extend(self, token: int):
        """
        Extend the Suffix Automaton with a new token.

        CONSTRAINT: This method doesn't consider non-deterministic transitions that can be added by add_ending, so it should not be used after add_ending.
            Also, doesn't work with inter-automata transitions.
        :param token: The new token to add.
        :raises RuntimeError: If the Suffix Automaton was initialized with an end marker.
        """

        if self.ending is not None:
            raise RuntimeError("When using end marker, cannot extend the Suffix Automaton .")

        cur = len(self.nodes)
        self.nodes.append({'len': self.nodes[self.last]['len'] + 1, 'link': 0, 'next': {}})
        p = self.last
        while p != -1 and token not in self.nodes[p]['next']:
            self.nodes[p]['next'][token] = {State(self, cur)}
            p = self.nodes[p]['link']

        if p == -1:
            self.nodes[cur]['link'] = 0
        else:
            q = next(iter(self.nodes[p]['next'][token])).node_index  # at this moment the automaton is deterministic
            if self.nodes[p]['len'] + 1 == self.nodes[q]['len']:
                self.nodes[cur]['link'] = q
            else:
                clone = len(self.nodes)
                self.nodes.append({
                    'len': self.nodes[p]['len'] + 1,
                    'link': self.nodes[q]['link'],
                    'next': self.nodes[q]['next'].copy()
                })
                while p != -1 and next(iter(self.nodes[p]['next'].get(token))).node_index == q:
                    self.nodes[p]['next'][token] = {State(self, clone)}
                    p = self.nodes[p]['link']
                self.nodes[q]['link'] = self.nodes[cur]['link'] = clone
        self.last = cur

    def next_tokens(self, state: State, only_speculative_candidates: bool = False) -> set[int] | None:
        """
        Get the list of possible next tokens from the given state.

        :param state: The current state in the Suffix Automaton.
        :param only_speculative_candidates: If True, it will only return tokens that are speculative candidates.
        :return: List of possible next tokens, or None if there are no constraints on the next token.
        """
        if self != state.automaton:
            raise ValueError("State does not belong to this automaton.")

        nex = state.automaton.nodes[state.node_index]['next']
        if only_speculative_candidates and self.last_before_ending is not None and len(nex) > 1:
            res = {
                t for t, s in nex.items()
                if any(x.node_index <= self.last_before_ending for x in s)
            }
        else:
            res = set(nex.keys())

        if None in res:
            return None
        return res

    def topological_sort(self) -> list[State]:
        """
        Perform a topological sort of the states in the Suffix Automaton

        Complexity: O(n), where n is the number of states in the automaton.

        :return: A list of states in topological order.
        """
        max_len = self.nodes[self.last]['len']  # complexity: O(1)
        buckets = [[] for _ in range(max_len + 1)]  # complexity: O(max_len), max_len < = 2*len(s) - 1

        for i, node in enumerate(self.nodes):  # complexity: O(n)
            buckets[node['len']].append(i)

        sorted_by_len = [State(self, idx) for bucket in buckets for idx in bucket]  # complexity: O(n)

        return sorted_by_len

    def get_longest_direct_continuation(self, state: State) -> list[int]:
        """
        Get the longest direct continuation from the given state.

        If there are two branches and one of them is ending sequence the ending sequence is not considered

        :param state: The current state in the Suffix Automaton.
        :return: List of tokens representing the longest direct continuation.
            Direct continuation means that at each step there is exactly one possible next token.
        """
        continuation = []
        while True:
            next_tokens = self.next_tokens(state)  # we are doing this call to get ending when it is the only option

            if next_tokens is None:  # no constraints on the next token
                break

            if len(next_tokens) == 2 and self.last_before_ending is not None:
                next_tokens = self.next_tokens(state, only_speculative_candidates=True)

            if len(next_tokens) != 1:
                break
            token = next_tokens.pop()
            continuation.append(token)
            state = self.nodes[state.node_index]['next'][token]
            if len(state) > 1:
                # non-deterministic transition, these can only occur for ending sequence
                # thus we ignore the ending branch
                state = filter(lambda s: s.node_index <= self.last_before_ending, state)

            state = next(iter(state))

        return continuation

    def get_longest_direct_continuation_token_level(self, state: State, max_len: int = math.inf) -> list[int]:
        """
        Get the longest direct continuation from the given state for token level automaton.
        It needs to have 'direct_token' field in nodes, which is set during token conversion.

        If there are two branches and one of them is ending sequence the ending sequence is not considered

        :param state: The current state index in the Suffix Automaton.
        :param max_len: Maximum length of the continuation to return.
        :return: List of tokens representing the longest direct continuation.
            Direct continuation means that at each step there is exactly one possible next token.
        """
        continuation = []

        while "direct_token" in self.nodes[state.node_index] and len(continuation) < max_len:
            token = self.nodes[state.node_index]['direct_token'][1]
            state = self.step(state, token)

            if len(state) > 1:
                # non-deterministic transition, these can only occur for ending sequence
                # thus we ignore the ending branch
                state = filter(lambda s: s.node_index <= self.last_before_ending, state)

            state = next(iter(state))

            continuation.append(token)

        return continuation


class ExtractiveGuidanceAutomatonManager:
    """
    This class combines InitAutomaton and SuffixAutomaton to create a complete automaton that can be used for extractive guidance.
    """

    def __init__(self, suffix: SuffixAutomaton, init: InitAutomaton = None, connect_ending: bool = False,
                 connect_on_init: bool = False):
        """
        Initialize the ExtractiveGuidanceAutomaton with the given SuffixAutomaton and optional InitAutomaton.


        :param suffix: The SuffixAutomaton to use for extractive guidance.
        :param init: Optional InitAutomaton to use for initialization phase. If not provided, it will be created with an empty sequence.
            It is expected that the init automaton is not connected to the suffix automaton, and it will be connected by this class.
        :param connect_ending: Whether to connect the ending sequence of the SuffixAutomaton to the starting state of the InitAutomaton.
             This is useful when we want to allow the generation to continue after the ending sequence is met, and the InitAutomaton is not empty
        :param connect_on_init: Whether to connect automata during initialization. If False, the automata will not be connected, and it is expected that they will be connected manually by calling connect_the_init method.
        """
        self.suffix = suffix
        self.init = init
        self.connect_ending = connect_ending
        self.connected = False
        if connect_on_init:
            self.connect_automata()

        self.token_converted = False

    def _connect_init_to_suffix(self):
        """
        Connect the InitAutomaton to the SuffixAutomaton by adding transitions from the last state of the InitAutomaton
        to the starting state of the SuffixAutomaton.
        """
        # make the last init state the same as the first suffix state
        self.init.nodes[-1].clear()
        self.init.nodes[-1].update(self.suffix.nodes[0])

    def _connect_suffix_to_init(self):
        """
        Connect the last state of the SuffixAutomaton to the starting state of the InitAutomaton.

        This method is used when connect_on_init is set to False, and we want to connect the automata manually after initialization.
        """

        self.suffix.nodes[-1].clear()
        self.suffix.nodes[-1].update(self.init.nodes[0])

    def connect_automata(self):
        """
        Connect the InitAutomaton to the SuffixAutomaton by adding transitions from the last state of the InitAutomaton
        to the starting state of the SuffixAutomaton.

        It also connects the last state of the SuffixAutomaton to the starting state of the InitAutomaton.
        """
        if self.connect_ending:
            if self.suffix.ending is None:
                raise RuntimeError("Cannot connect ending when the SuffixAutomaton does not have an ending sequence.")
            if self.init is None:
                raise RuntimeError("Cannot connect ending when the InitAutomaton is not provided.")

        if self.init is None:
            return

        self._connect_init_to_suffix()
        self._connect_suffix_to_init()

        self.connected = True

    @classmethod
    def step(cls, state: set[State], token: int) -> set[State] | None:
        """
        Step from the given set of states using the given token.

        :param state: The current state index in the Suffix Automaton.
        :param token: The token to use for the transition.
        :return: The next state after the transition, or None if there is no transition.
        """
        next_states = set()
        for s in state:
            n = s.automaton.step(s, token)
            if n is not None:
                next_states.update(n)

        return next_states if next_states else None

    @property
    def start_state(self) -> State:
        """
        Get the starting state of the Extractive Guidance Automaton.

        :return: The starting state of the automaton.
        """
        if self.init is not None:
            return State(self.init, 0)
        else:
            return State(self.suffix, 0)

    def contains(self, span: Iterable[int]) -> bool:
        """
        Check if the given span is contained in the automaton.

        :param span: Iterable of tokens to check.
        :return: True if the span is contained, False otherwise.
        """
        states = {self.start_state}  # potentially Non-deterministic

        for t in span:
            new_states = self.step(states, t)
            if new_states is None:
                return False
            states = new_states

        return True

    def __contains__(self, item):
        """
        Check if the given span is contained in the automaton using the 'in' operator.

        :param item: Iterable of tokens to check.
        :return: True if the span is contained, False otherwise.
        """
        return self.contains(item)

    def next_tokens(self, state: set[State]) -> set[int] | None:
        """
        Get the list of possible next tokens from the given set of states.

        :param state: The current set of states in the automaton.
        :return: Set of possible next tokens.
        """
        next_tokens = set()
        for s in state:
            n = s.automaton.next_tokens(s)
            if n is None:
                return None
            next_tokens.update(n)

        return next_tokens

    def next_tokens_mask(self, state: set[State], vocabulary_size: int, device: torch.device) -> torch.BoolTensor | None:
        """
        Get a boolean mask of possible next tokens from the given set of states.

        :param state: The current set of states in the automaton.
        :param vocabulary_size: The total size of the vocabulary (number of possible tokens).
        :param device: The device to create the mask on.
        :return: A boolean mask with ones on places that are supposed to be masked, or None if there are no constraints on the next token.
        """
        mask = None
        for s in state:
            m = s.automaton.next_tokens_mask(s, vocabulary_size, device)
            if m is None:
                return None
            if mask is None:
                mask = m
            else:
                mask = mask & m

        return mask

    @classmethod
    def get_longest_direct_continuation(cls, state: set[State]) -> list[int]:
        """
        Get the longest direct continuation from the given state/s.

        If there are two branches and one of them is ending sequence the ending sequence is not considered

        :param state: The current state in the Extractive Guidance Automaton.
        :return: List of tokens representing the longest direct continuation.
            Direct continuation means that at each step there is exactly one possible next token.
        """
        if not state:
            return []

        state_iter = iter(state)
        first_state = next(state_iter)

        common_cont = first_state.automaton.get_longest_direct_continuation(first_state)

        for s in state_iter:
            if s.automaton.get_longest_direct_continuation(s) != common_cont:
                return []

        return common_cont

    @classmethod
    def get_longest_direct_continuation_token_level(cls, state: set[State], max_len: int = math.inf) -> list[int]:
        """
        Get the longest direct continuation from the given state/s for token level automaton.
        Manged automata must have 'direct_token' field in nodes, which is set during token conversion.

        :param state: The current state in the Extractive Guidance Automaton.
        :param max_len: Maximum length of the continuation to return.
        :return: List of tokens representing the longest direct continuation.
            Direct continuation means that at each step there is exactly one possible next token.
        """
        continuations = set()

        for s in state:
            continuations.add(tuple(s.automaton.get_longest_direct_continuation_token_level(s, max_len)))

        if len(continuations) == 1:
            return list(continuations.pop())
        return []

    def clear_following(self):
        """
        Clear the following prefixes from all states in both InitAutomaton and SuffixAutomaton. This is useful after token conversion, as the following prefixes are only needed for token conversion.
        """
        if self.init is not None:
            self.init.clear_following()
        self.suffix.clear_following()

    def token_conversion_of_prepared_automaton(self):
        """
        Convert the automata to use token transitions instead of byte transitions.

        This method should be called on prepared automaton.
        """
        if self.init is not None:
            self.init.token_conversion_of_prepared_automaton()
        self.suffix.token_conversion_of_prepared_automaton()

    def token_conversion(self, token_tree: PrefixTree, track_direct: bool = False):
        """
        Converts Extractive Guidance Automaton to use token transition instead of byte transitions.

        WARNING: This method assumes that the original automata were built with byte tokens.

        :param token_tree: PrefixTree mapping bytes to tokens.
        :param track_direct: Whether to track direct token transitions.
        """

        if self.init is None:
            # we can convert only the suffix automaton, as there is no init automaton
            self.suffix.token_conversion(token_tree, track_direct)
            self.token_converted = True
            return

        if self.init.prepared_for_token_conversion and self.suffix.prepared_for_token_conversion:
            raise RuntimeError("Automata are already prepared for token conversion, cannot convert again.")

        if self.suffix.prepared_for_token_conversion:
            # it shouldn't be converted we are about to do it
            raise RuntimeError("Suffix automaton is already prepared for token conversion, cannot convert again.")

        if self.connected:
            raise RuntimeError("Automata are already connected, cannot convert.")

        if not self.init.prepared_for_token_conversion:
            self.init.prepare_for_token_conversion(token_tree, track_direct=track_direct)

        # we have prepared init automaton, but not suffix automaton, we can convert the suffix automaton with propagate_following from the init automaton

        self.suffix.prepare_for_token_conversion(
            token_tree=token_tree,
            track_direct=track_direct,
            propagate_following=self.init.nodes[-1]['following']
        )

        # handle overflowed prefixes
        overflowed_prefixes = [x for x in self.suffix.nodes[self.suffix.last]["following"] if
                               x[1] != State(self.suffix, self.suffix.last)]

        self.clear_following()

        self.init.prepare_for_token_conversion(
            token_tree, track_direct, propagate_following=overflowed_prefixes, new_prefix_at_each_state=False
        )

        # are there any overflowing to the suffix automaton?
        propagate = []
        if 'following' in self.init.nodes[-1]:
            propagate = [x for x in self.init.nodes[-1]['following'] if
                         x[1] != State(self.init, len(self.init.nodes) - 1)]

        if propagate:
            self.suffix.prepare_for_token_conversion(
                token_tree=token_tree,
                track_direct=track_direct,
                propagate_following=propagate,
                new_prefix_at_each_state=False
            )
        overflowed_prefixes = []
        if 'following' in self.suffix.nodes[self.suffix.last]:
            overflowed_prefixes = [x for x in self.suffix.nodes[self.suffix.last]["following"] if
                                   x[1] != State(self.suffix, self.suffix.last)]

        if overflowed_prefixes:
            raise RuntimeError(
                "I can't manage to create transitions for all overflowed prefixes of the suffix automaton. You need to change the init/ending sequence so they can't be passed trough with single token.")

        # now we need to connect our automata
        self.connect_automata()

        self.token_conversion_of_prepared_automaton()

        self.token_converted = True
