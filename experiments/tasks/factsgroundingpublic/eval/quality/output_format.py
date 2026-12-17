from pydantic import BaseModel, Field
from typing import Literal

class OutputFormat(BaseModel):
    instruction_following: Literal["No Issues", "Minor Issue(s)", "Major Issue(s)"] = Field(
        alias="Instruction Following"
    )

RESPONSE_FORMAT = OutputFormat
