from pydantic import BaseModel, Field
from typing import Annotated, List, Literal

# Length limits guard against degenerate repetition loops of the judge (generation ending at max tokens).
# They are set well above what was observed in non-truncated responses (max / p99.9):
#   evidence quote 817 / 676 chars, evidence items 5 / 5, rationale 662 / 475 chars, text 584 / 477 chars,
#   statements per response 56 / 50
EvidenceQuote = Annotated[str, Field(max_length=1000)]


class Statement(BaseModel):
    text: str = Field(max_length=800)
    evidence: list[EvidenceQuote] = Field(max_length=5)
    rationale: str = Field(max_length=800)
    classification: Literal["True", "True, but wrong citation", "Unverifiable", "False"]


class OutputFormat(BaseModel):
    statements: List[Statement] = Field(max_length=100)


RESPONSE_FORMAT = OutputFormat
