from abc import ABC, abstractmethod
from typing import Callable

import torch
from transformers import PreTrainedTokenizerBase

from extractivelyguidedgeneration.utils import OLMO3_THINKING_MODELS


class AfterGenerationTrigger(ABC):
    """
    Base class for triggers that activate after a specific generation condition is met.
    """

    def __init__(self):
        self.seen = False

    def __call__(self, input_ids: torch.Tensor) -> bool:
        """
        Check if the trigger condition is met based on the input token IDs.

        :param input_ids: The tensor of input token IDs generated so far.
        :return: True if the trigger condition is met, False otherwise.
        """

        if self.seen:
            return True

        self.seen = self.condition(input_ids)
        return self.seen

    @abstractmethod
    def condition(self, input_ids: torch.Tensor) -> bool:
        """
        Define the specific condition that activates the trigger. This method should be implemented by subclasses.

        :param input_ids: The tensor of input token IDs generated so far.
        :return: True if the specific condition is met, False otherwise.
        """
        pass


class AfterTokenGenerationTrigger(AfterGenerationTrigger):
    """
    A trigger that activates after a specific token is generated.
    """

    def __init__(self, token_id: int):
        """
        Initialize the trigger with the token ID that should activate it.

        :param token_id: The token ID that triggers the function when generated.
        """
        super().__init__()
        self.token_id = token_id

    def condition(self, input_ids: torch.Tensor) -> bool:
        return self.token_id in input_ids


class AfterStringGenerationTrigger(AfterGenerationTrigger):
    """
    A trigger that activates after a specific string is generated.
    """

    def __init__(self, target_string: str, tokenizer: PreTrainedTokenizerBase):
        """
        Initialize the trigger with the target string and tokenizer.

        :param target_string: The string that triggers the function when generated.
        :param tokenizer: The tokenizer used to convert the string to token IDs.
        """
        super().__init__()
        self.target_string = target_string
        self.tokenizer = tokenizer

    def condition(self, input_ids: torch.Tensor) -> bool:
        decoded_string = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)
        return self.target_string in decoded_string


def get_default_trigger(tokenizer: PreTrainedTokenizerBase) -> Callable[[torch.Tensor], bool]:
    """
    Get a default trigger function based on the tokenizer.

    :param tokenizer: The tokenizer to determine the trigger for.
    """

    if tokenizer.name_or_path in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
        return AfterStringGenerationTrigger("<|start|>assistant<|channel|>final<|message|>", tokenizer)

    elif tokenizer.name_or_path in {"Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"} or tokenizer.name_or_path in OLMO3_THINKING_MODELS:
        # Olmo 3 Think uses the same <think>...</think> framing as Qwen 3.
        end_think_token_id = tokenizer.convert_tokens_to_ids("</think>")
        assert isinstance(end_think_token_id, int)

        return AfterTokenGenerationTrigger(end_think_token_id)
    elif tokenizer.name_or_path in {"google/gemma-4-31B-it", "QuantTrio/gemma-4-31B-it-AWQ", "google/gemma-4-31B-it-qat-q4_0-unquantized"}:
        # Gemma 4 closes its thinking block using the <channel|> token
        end_think_token_id = tokenizer.convert_tokens_to_ids("<channel|>")
        assert isinstance(end_think_token_id, int)

        return AfterTokenGenerationTrigger(end_think_token_id)
    else:
        # default trigger that always returns True (always apply guidance)
        return lambda input_ids: True
