from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, JsonValue, TypeAdapter, model_validator

Name = Annotated[str, Field(min_length=1)]
Scalar = str | int | float | bool | None
Year = Annotated[int, Field(ge=1, le=9999)]
Statistic = Literal["mean", "sum", "median", "min", "max", "count"]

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
    analysis_fact_ids: list[Name] = Field(
        default_factory=list,
        description="For web research, IDs from analysis.facts. Prefer IDs cited in analyst findings.",
    )
    continuation_of: Name | None = Field(
        default=None, description="Session ID of the incomplete assignment this delegate call continues.",
    )
    full_report: bool = Field(
        default=False,
        description="Full report: two chart types for analysis, three distinct relevant pages for research.",
    )


class ToolCall(Message):
    action: Literal["call_tool"]
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue]
    rationale: str = Field(min_length=1, max_length=240)


class Finding(Message):
    text: Name
    fact_ids: list[Name] = Field(min_length=1)


class AnalysisNarrative(Message):
    selection_description: Name
    findings: list[Finding]
    limitations: list[Name]
    research_questions: list[Name]


class WebFinding(Message):
    text: Name
    relevance: Name
    page_ids: list[Name] = Field(min_length=1, description="IDs from successful read_page results.")


class ResearchNarrative(Message):
    findings: list[WebFinding]
    hypotheses: list[WebFinding]
    gaps: list[Name]


class Complete(Message):
    action: Literal["complete"]
    summary: str = Field(min_length=1)
    status: Literal["ok", "partial"]
    rationale: str = Field(min_length=1, max_length=240)
    analysis: AnalysisNarrative | None = None
    research: ResearchNarrative | None = None


CHILD_ACTION = TypeAdapter(Annotated[ToolCall | Complete, Field(discriminator="action")])


class SourceStatement(Message):
    text: Name
    source_ids: list[Name] = Field(min_length=1, description="page_id values from research.sources.")


class EvidenceStatement(SourceStatement):
    fact_ids: list[Name] = Field(min_length=1, description="IDs from analysis.facts.")


class FinalizeReport(Message):
    title: Name | None = None
    summary: Name
    summary_fact_ids: list[Name] = Field(default_factory=list)
    analysis: list[Finding] = Field(default_factory=list)
    external: list[SourceStatement] = Field(default_factory=list)
    discussion: list[EvidenceStatement] = Field(default_factory=list)
    hypotheses: list[EvidenceStatement] = Field(default_factory=list)
    conclusions: list[Finding] = Field(default_factory=list)
    limitations: list[Name] = Field(default_factory=list)
    further_work: list[Name] = Field(default_factory=list)


class PageRequest(Message):
    url: HttpUrl


class PageResult(Message):
    url: HttpUrl
    title: Name
    text: Name
    published_on: date | None = None
    truncated: bool = False
    retrieved_via: Literal["direct", "srezai"] = "direct"


class ResearchSource(Message):
    page_id: Name
    url: HttpUrl
    title: Name
    published_on: date | None = None


class ResearchReport(ResearchNarrative):
    sources: list[ResearchSource]


class AnalysisPlan(Message):
    iso_codes: list[str] = Field(min_length=1, max_length=12)
    years: list[int] = Field(min_length=1, max_length=150)
    metrics: list[str] = Field(min_length=1, max_length=5)
    chart_metric: str


class AnalysisResult(Message):
    chart: str
    rows: list[dict[str, str | int | float | None]]
    missing_values: dict[str, int]


class YearRange(Message):
    start: Year
    end: Year

    @model_validator(mode="after")
    def check_order(self):
        if self.end < self.start:
            raise ValueError("end must be at least start")
        return self


class Selection(Message):
    filters: dict[Name, list[Scalar]] = Field(
        default_factory=dict, description="Exact allowed values per column. Columns combine with AND.",
    )
    year_range: YearRange | None = Field(default=None, description="Inclusive bounds on year.")


class InspectRequest(Message):
    sample_size: int = Field(default=5, ge=0, le=10)


class ColumnProfile(Message):
    name: str
    dtype: str
    missing: int
    unit: str | None = None


class CsvInspection(Message):
    source: str
    row_count: int
    columns: list[ColumnProfile]
    countries: list[dict[str, Scalar]]
    years: list[int]
    sample: list[dict[str, Scalar]]


class AggregateRequest(Message):
    selection: Selection = Field(default_factory=Selection)
    group_by: list[Name] = Field(default_factory=list, max_length=4)
    metrics: list[Name] = Field(default_factory=list, max_length=12, description="Omit for a filtered sample.")
    statistic: Statistic = "mean"
    units: dict[Name, Name] = Field(
        default_factory=dict, description="Custom units for columns without a known unit. % assumes a 0–100 scale.",
    )
    sample_size: int = Field(default=0, ge=0, le=10)
    limit: int = Field(default=60, ge=1, le=150, description="Maximum number of returned facts.")


class CompareRequest(AggregateRequest):
    metrics: list[Name] = Field(min_length=1, max_length=12)
    baseline: YearRange
    target: YearRange
    limit: int = Field(default=12, ge=1, le=50, description="Maximum number of compared metric/group pairs.")


class PlotRequest(Message):
    selection: Selection = Field(default_factory=Selection)
    kind: Literal["line", "grouped_bar"]
    x: Name
    series: Name | None = None
    metrics: list[Name] = Field(min_length=1, max_length=12, description="Metrics must use the same unit.")
    statistic: Statistic = "mean"
    units: dict[Name, Name] = Field(default_factory=dict)
    title: Name
    x_label: Name
    y_label: Name = Field(description="Axis label without units; the plot adds the metric unit.")
    caption: Name
    metric_labels: dict[Name, Name] = Field(default_factory=dict)
    legend_title: Name | None = None


class Coverage(Message):
    selection: Selection
    row_count: int
    years: list[int]
    missing_years: list[int]
    unavailable_values: dict[str, list[Scalar]]
    missing_columns: list[str]
    missing_values: dict[str, int]


class Calculation(Message):
    coverage: Coverage
    group_by: list[str]
    metrics: list[str]
    statistic: Statistic
    baseline: YearRange | None = None
    target: YearRange | None = None


class NumericFact(Message):
    id: str
    metric: str
    statistic: Statistic
    value: float
    unit: str
    group: dict[str, Scalar]
    years: list[int]
    compared_to_years: list[int] = Field(default_factory=list)
    rank: int | None = None


class PeriodGap(Message):
    metric: str
    group: dict[str, Scalar]
    period: Literal["baseline", "target"]
    missing_years: list[int]
    missing_values: int


class CalculationResult(Message):
    calculation: Calculation
    facts: list[NumericFact] = Field(default_factory=list)
    gaps: list[PeriodGap] = Field(default_factory=list)
    sample: list[dict[str, Scalar]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class Chart(Message):
    id: str
    path: str
    kind: Literal["line", "grouped_bar"]
    title: str
    caption: str
    unit: str
    calculation: Calculation


class PlotResult(Message):
    coverage: Coverage
    chart: Chart | None = None
    limitations: list[str] = Field(default_factory=list)


class AnalystReport(Message):
    source: str
    narrative: AnalysisNarrative | None = None
    calculations: list[Calculation]
    facts: list[NumericFact]
    charts: list[Chart]
    limitations: list[str]


class SearchQuery(Message):
    query: str = Field(min_length=1, max_length=300)


class SearchHit(Message):
    title: Name
    url: HttpUrl
    snippet: str


class SearchResult(Message):
    query: str
    hits: list[SearchHit]


Status = Literal["ok", "partial", "error", "limit"]


class ToolResult(Message):
    id: str
    tool: str
    value: AnalysisResult | CsvInspection | CalculationResult | PlotResult | SearchResult | PageResult


class ChildResult(Message):
    parent_id: str
    session_id: str
    assignment: Assignment
    status: Status
    reason: str
    summary: str | None = None
    results: list[ToolResult]
    analysis: AnalystReport | None = None
    research: ResearchReport | None = None
    errors: list[str] = Field(default_factory=list)


class RunResult(Message):
    parent_id: str
    status: Status
    reason: str
    report: FinalizeReport | None = None
    children: list[ChildResult]
    resolved_by: dict[str, str] = Field(default_factory=dict)
    gaps: list[str] = Field(default_factory=list)
    html_path: str
    artifacts_dir: str
