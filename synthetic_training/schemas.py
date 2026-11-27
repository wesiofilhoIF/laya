from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ProposedQuestion(StrictModel):
    query: str = Field(min_length=8, max_length=320)
    language: Literal["pt", "en", "mixed"]
    style: Literal["direct", "informal", "typo", "technical"]
    target_claim: str = Field(min_length=3, max_length=240)


class DocumentQuestions(StrictModel):
    doc_id: str = Field(min_length=8, max_length=80)
    questions: list[ProposedQuestion] = Field(min_length=1, max_length=4)


class QueryBatch(StrictModel):
    documents: list[DocumentQuestions] = Field(min_length=1, max_length=8)


class LabelDistribution(StrictModel):
    relevance: dict[Literal["0", "1", "2"], float]
    sufficient: dict[Literal["false", "true"], float]
    rationale: str = Field(min_length=3, max_length=500)

    @field_validator("relevance")
    @classmethod
    def relevance_distribution(cls, value):
        if set(value) != {"0", "1", "2"} or any(not 0 <= p <= 1 for p in value.values()):
            raise ValueError("relevance must contain probabilities for classes 0, 1, 2")
        if abs(sum(value.values()) - 1.0) > 0.03:
            raise ValueError("relevance probabilities must sum to 1")
        return {k: v / sum(value.values()) for k, v in value.items()}

    @field_validator("sufficient")
    @classmethod
    def sufficient_distribution(cls, value):
        if set(value) != {"false", "true"} or any(not 0 <= p <= 1 for p in value.values()):
            raise ValueError("sufficient must contain probabilities for false and true")
        if abs(sum(value.values()) - 1.0) > 0.03:
            raise ValueError("sufficient probabilities must sum to 1")
        return {k: v / sum(value.values()) for k, v in value.items()}


class CandidateLabel(StrictModel):
    candidate_id: str = Field(min_length=8, max_length=80)
    relevance: LabelDistribution


class LabelBatch(StrictModel):
    labels: list[CandidateLabel] = Field(min_length=1, max_length=64)


class LayaQuestionScore(StrictModel):
    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str] = Field(min_length=3, max_length=3)


class LayaQuestionNoul(StrictModel):
    type: Literal["noul"] = "noul"
    instructions: str


class LayaExample(StrictModel):
    state: str = Field(min_length=1)
    questions: dict[str, LayaQuestionScore | LayaQuestionNoul]
    expected: dict[str, int | bool] | None = None
    gold: dict[str, dict[str, dict[str, float]]] | None = None

    @model_validator(mode="after")
    def valid_target(self):
        if (self.expected is None) == (self.gold is None):
            raise ValueError("an example must contain exactly one of expected or gold")
        if set(self.questions) != {"relevance", "sufficient"}:
            raise ValueError("expected question ids relevance and sufficient")
        if self.expected is not None:
            if self.expected.get("relevance") not in (0, 1, 2) or type(self.expected.get("sufficient")) is not bool:
                raise ValueError("expected labels must be relevance 0/1/2 and sufficient bool")
        return self
