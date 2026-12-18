from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, JsonValue, TypeAdapter

Role = Literal["data_analyst", "web_researcher"]


class Message(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, revalidate_instances="always",
    )


class Assignment(Message):
    assignee: Role
    task: str = Field(min_length=1)
    expected_result: str = Field(min_length=1)
    inputs: dict[str, JsonValue] = Field(default_factory=dict)
    links: list[HttpUrl] = Field(default_factory=list)
    result_refs: list[str] = Field(default_factory=list)


class ToolCall(Message):
    action: Literal["call_tool"]
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue]
    rationale: str = Field(min_length=1, max_length=240)


class Complete(Message):
    action: Literal["complete"]
    summary: str = Field(min_length=1)
    status: Literal["ok", "partial"]
    rationale: str = Field(min_length=1, max_length=240)


CHILD_ACTION = TypeAdapter(Annotated[ToolCall | Complete, Field(discriminator="action")])


class FinalizeReport(Message):
    summary: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class PageRequest(Message):
    url: HttpUrl


class PageResult(Message):
    url: HttpUrl
    title: str
    text: str


class AnalysisPlan(Message):
    iso_codes: list[str] = Field(min_length=1, max_length=12)
    years: list[int] = Field(min_length=1, max_length=150)
    metrics: list[str] = Field(min_length=1, max_length=5)
    chart_metric: str


class AnalysisResult(Message):
    chart: str
    rows: list[dict[str, str | int | float | None]]
    missing_values: dict[str, int]


class SearchQuery(Message):
    query: str = Field(min_length=1, max_length=400)


class SearchHit(Message):
    title: str
    url: str
    snippet: str


class SearchResult(Message):
    query: str
    hits: list[SearchHit]


Status = Literal["ok", "partial", "error", "limit"]


class ToolResult(Message):
    id: str
    tool: str
    value: AnalysisResult | SearchResult | PageResult


class ChildResult(Message):
    parent_id: str
    session_id: str
    assignment: Assignment
    status: Status
    reason: str
    summary: str | None = None
    results: list[ToolResult]


class RunResult(Message):
    parent_id: str
    status: Status
    reason: str
    report: FinalizeReport | None = None
    children: list[ChildResult]
