"""What a detector reports."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from emersight.model import AttributeValue


class Finding(BaseModel):
    """An episode flagged by a structural detector.

    Findings are content-free: they name the detector, the pathology it
    looks for, the agents involved and the spans that are the evidence. A
    judge may later classify the episode; the experiment scores it against
    injected ground truth.
    """

    model_config = ConfigDict(frozen=True)

    detector: str
    pathology: str
    agents: tuple[str, ...]
    spans: tuple[str, ...]
    summary: str
    details: dict[str, AttributeValue] = Field(default_factory=dict)
