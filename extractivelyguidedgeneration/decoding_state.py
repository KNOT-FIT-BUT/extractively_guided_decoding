import dataclasses
from typing import Optional

import torch

from extractivelyguidedgeneration.suffix_automaton import State


@dataclasses.dataclass
class DecodingState:
    automaton_state: set[State]
    speculating: bool = False
    speculating_truncated: bool = False
    speculative_tokens: Optional[torch.LongTensor] = None
    speculative_confirmed_length: int = 0  # useful for speculative decoding, it is number of confirmed speculative tokens
    just_switched_off_speculation: bool = False  # to handle the edge case when we just switched from speculative to extractive