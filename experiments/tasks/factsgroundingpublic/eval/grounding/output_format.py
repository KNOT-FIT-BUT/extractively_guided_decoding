from pydantic import BaseModel, Field
from typing import Literal, Optional, List


class SentenceEvaluation(BaseModel):
    sentence: str = Field(description="The exact sentence from the model's response being evaluated.")
    label: Literal["supported", "not_supported", "no_rad"] = Field(
        description="Verdict for the sentence."
    )
    rationale: str = Field(description="Detailed justification for the label, referencing the context.")
    excerpt: Optional[str] = Field(
        default=None,
        description="Direct quote(s) from the context document supporting or refuting the sentence; null if none.",
    )


class GroundingEvaluation(BaseModel):
    evaluations: List[SentenceEvaluation] = Field(
        description="One evaluation entry per sentence of the model's response, in the same order as they appear."
    )


RESPONSE_FORMAT = GroundingEvaluation
