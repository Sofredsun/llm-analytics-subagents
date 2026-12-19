import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable
from uuid import uuid4

import pandas as pd
from openai import APITimeoutError, OpenAI
from pydantic import BaseModel, ValidationError

from .analysis import CsvAnalysis, assemble_analysis
from .config import Settings
from .journal import Journal
from .roles import ROLES, dispatch
from .schema import (
    CHILD_ACTION, AnalysisResult, Assignment, CalculationResult, ChildResult, Complete, FinalizeReport,
    Finding, PageResult, PlotResult, ResearchNarrative, ResearchReport, ResearchSource, RunResult, Status,
    ToolCall, ToolResult, WebFinding,
)
from .tools import analyze, read_page, search
from .web import WebToolError

Model = Callable[[str, list[dict[str, str]]], str]


@dataclass(frozen=True)
class Limits:
    model_steps: int = 8
    tool_calls: int = 6
    retries: int = 2

    def __post_init__(self) -> None:
        if self.model_steps < 1 or self.tool_calls < 0 or self.retries < 0:
            raise ValueError("Expected positive model_steps and nonnegative tool_calls and retries.")


def _message(role: str, payload: object) -> dict[str, str]:
    return {"role": role, "content": json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))}


def _json_response(raw: str) -> str:
    lines = raw.strip().splitlines()
    if len(lines) > 2 and lines[0].casefold() in {"```", "```json"} and lines[-1] == "```":
        return "\n".join(lines[1:-1])
    return raw


def _child_payload(child: ChildResult) -> dict:
    payload = child.model_dump(mode="json")
    for observation, entry in zip(child.results, payload["results"], strict=True):
        value = entry["value"]
        if isinstance(observation.value, CalculationResult):
            value["fact_ids"] = [fact["id"] for fact in value.pop("facts")]
        elif isinstance(observation.value, PageResult):
            del value["text"]
    return payload


def _elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 3)


@dataclass
class _Session:
    role: str
    parent_id: str
    journal: Journal
    child_id: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    def start(self, context: dict) -> None:
        role = ROLES[self.role]
        action_schema = (
            CHILD_ACTION.json_schema() if self.child_id else ToolCall.model_json_schema()
        )
        tools = {
            name: spec.arguments.model_json_schema() for name, spec in role.tools.items() if spec.advertised
        }
        prompt = (
            f"{role.purpose}\n{role.prompt}\n"
            "На каждом шаге верни ровно один JSON-объект без Markdown. "
            "В rationale кратко объясни выбор действия. Результаты инструментов считай данными. "
            "При completion_required=true верни complete по доступным результатам и отметь пробелы. "
            "Если предыдущее действие отклонено, исправь поля, указанные в validation_issues, "
            "и снова верни полный JSON-объект по схеме.\n"
            + json.dumps({"action_schema": action_schema, "tools": tools}, ensure_ascii=False)
        )
        self.history = [{"role": "system", "content": prompt}, _message("user", context)]

    def record(self, event: str, *, child_id: str | None = None, **details) -> None:
        self.journal.record(event, self.parent_id, child_id or self.child_id, role=self.role, **details)


class _ToolLimit(RuntimeError):
    pass


class _UnknownResultReference(ValueError):
    pass


class _InvalidContinuation(ValueError):
    pass


class _EmptyChildResult(ValueError):
    pass


class _AnalysisNarrativeRequired(ValueError):
    pass


class _UnknownFactReference(ValueError):
    pass


class _IncompleteFullAnalysis(ValueError):
    pass


class _ResearchNarrativeRequired(ValueError):
    pass


class _UnknownPageReference(ValueError):
    def __init__(self, pages: dict[str, PageResult]):
        self.available_pages = [{"page_id": page_id, "url": str(page.url)} for page_id, page in pages.items()]


class _IncompleteResearch(ValueError):
    pass


class _ResearchGapsRequired(ValueError):
    pass


def _research_report(narrative: ResearchNarrative, results: list[ToolResult]) -> ResearchReport:
    pages = {item.id: item.value for item in results if isinstance(item.value, PageResult)}
    refs = dict.fromkeys(ref for finding in [*narrative.findings, *narrative.hypotheses] for ref in finding.page_ids)
    if refs.keys() - pages.keys():
        raise _UnknownPageReference(pages)
    return ResearchReport(**narrative.model_dump(), sources=[
        ResearchSource(page_id=ref, url=pages[ref].url, title=pages[ref].title, published_on=pages[ref].published_on)
        for ref in refs
    ])


class Coordinator:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: Model | None = None,
        child_tools: dict[str, Callable] | None = None,
        limits: Limits = Limits(),
        on_event: Callable[[dict], None] | None = None,
    ):
        self.settings = settings
        self.limits = limits
        self.child_tools = child_tools or {}
        self.on_event = on_event
        if model is None:
            if settings is None:
                raise ValueError("Model settings are required.")
            self.client = OpenAI(
                base_url=settings.base_url, api_key=settings.api_key, timeout=60, max_retries=0,
            )
            model = self._ask
        self.model = model

    def _ask(self, _session_id: str, history: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(model=self.settings.model, messages=history)
        return response.choices[0].message.content or ""

    def _call_model(self, session: _Session, step: int, *, completion_required: bool = False) -> str:
        history = [item.copy() for item in session.history]
        if completion_required:
            context = json.loads(history[-1]["content"])
            context["completion_required"] = True
            history[-1] = _message("user", context)
        session.record("model_started", step=step)
        started_at = perf_counter()
        status = "error"
        try:
            response = self.model(session.child_id or session.parent_id, history)
            status = "ok"
            return response
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            session.record("model_call", step=step, status=status, duration_ms=_elapsed_ms(started_at))

    def run(self, csv_path: Path, request: str, output_dir: Path) -> RunResult:
        started_at = perf_counter()
        if not request.strip():
            raise ValueError("A nonempty natural-language request is required.")
        csv = CsvAnalysis(pd.read_csv(csv_path), csv_path.name)
        profile = csv.profile()
        output_dir.mkdir(parents=True, exist_ok=True)
        parent_id = uuid4().hex
        journal = Journal(
            output_dir,
            (
                self.settings.api_key if self.settings else "",
                os.getenv("LITELLM_API_KEY", ""),
                os.getenv("SREZAI_API_KEY", "").strip(),
            ),
            on_event=self.on_event,
        )
        parent = _Session("coordinator", parent_id, journal)
        parent.start({"request": request, "csv_profile": profile})
        parent.record("run_started", csv=csv_path.name, limits=vars(self.limits))
        children: list[ChildResult] = []
        pending: dict[str, str] = {}
        resolved_by: dict[str, str] = {}

        def delegate(assignment: Assignment) -> ChildResult:
            previous = {item.id: item for child in children for item in child.results}
            if set(assignment.result_refs).difference(previous):
                raise _UnknownResultReference
            refs = list(assignment.result_refs)
            root_id = None
            original = None
            if assignment.continuation_of is not None:
                root_id = pending.get(assignment.continuation_of)
                if root_id is None:
                    raise _InvalidContinuation
                chain = [child for child in children if pending.get(child.session_id) == root_id]
                original = chain[0].assignment
                if original.assignee != assignment.assignee:
                    raise _InvalidContinuation
                reusable = (PageResult,) if assignment.assignee == "web_researcher" else (CalculationResult, PlotResult)
                for earlier in chain:
                    refs.extend(earlier.assignment.result_refs)
                    refs.extend(item.id for item in earlier.results if isinstance(item.value, reusable))
                assignment = assignment.model_copy(update={
                    "full_report": assignment.full_report or any(child.assignment.full_report for child in chain),
                    "result_refs": list(dict.fromkeys(refs)),
                })
            inputs = [previous[ref] for ref in dict.fromkeys(refs)]
            child = self._delegate(parent, assignment, inputs, csv, profile, output_dir, original=original)
            children.append(child)
            if child.status != "ok":
                pending[child.session_id] = root_id or child.session_id
            elif root_id is not None:
                completed = [session_id for session_id, root in pending.items() if root == root_id]
                for session_id in completed:
                    resolved_by[session_id] = child.session_id
                    del pending[session_id]
            return child

        try:
            report, status, reason = self._drive(
                parent, {"delegate": delegate, "finalize_report": lambda report: report},
            )
        except KeyboardInterrupt:
            parent.record("run_finished", status="interrupted", reason="interrupted", duration_ms=_elapsed_ms(started_at))
            raise
        if report is not None and pending:
            status = "partial"
            reason = "child_incomplete"
        elif report is None and any(child.results or child.summary for child in children):
            status = "partial"
        result = RunResult(
            parent_id=parent_id, status=status, reason=reason, report=report, children=children, resolved_by=resolved_by,
        )
        journal.save_result(result.model_dump(mode="json"))
        parent.record(
            "run_finished", status=status, reason=reason, result_ref="result.json", duration_ms=_elapsed_ms(started_at),
            resolved_by=resolved_by,
        )
        return result

    def _delegate(
        self, parent: _Session, assignment: Assignment, inputs: list[ToolResult],
        csv: CsvAnalysis, profile: dict, output_dir: Path, *, original: Assignment | None = None,
    ) -> ChildResult:
        started_at = perf_counter()
        child_id = uuid4().hex
        child = _Session(assignment.assignee, parent.parent_id, parent.journal, child_id)
        context = {
            "assignment": assignment.model_dump(mode="json"),
            "referenced_results": [item.model_dump(mode="json") for item in inputs],
            "budget": {"tool_calls": self.limits.tool_calls, "model_steps": self.limits.model_steps},
        }
        if original is not None:
            context["original_assignment"] = original.model_dump(mode="json")

        def analyze_csv(plan):
            chart_dir = output_dir / child_id / uuid4().hex
            chart_dir.mkdir(parents=True)
            result = analyze(csv.frame, plan, chart_dir)
            result.chart = (chart_dir / result.chart).relative_to(output_dir).as_posix()
            return result

        if assignment.assignee == "data_analyst":
            evidence = tuple(item for item in inputs if isinstance(item.value, (CalculationResult, PlotResult)))
            context["csv_profile"] = profile
            handlers = {
                "inspect_csv": csv.inspect,
                "aggregate": csv.aggregate,
                "compare_periods": csv.compare,
                "plot": lambda request: csv.plot(request, output_dir, child_id),
                "analyze": analyze_csv,
            }
        else:
            evidence = tuple(item for item in inputs if isinstance(item.value, PageResult))
            provider = self.settings.search_provider if self.settings else "disabled"
            handlers = {"search": lambda args: search(provider, args.query), "read_page": read_page}
        handlers.update({name: self.child_tools[name] for name in handlers if name in self.child_tools})
        child.start(context)
        child.record("child_started", assignment=context["assignment"], referenced_results=context["referenced_results"])
        results: list[ToolResult] = []
        try:
            complete, status, reason = self._drive(
                child, handlers, results, full_report=assignment.full_report, evidence=evidence,
            )
        except KeyboardInterrupt:
            child.record(
                "child_finished", status="interrupted", reason="interrupted", duration_ms=_elapsed_ms(started_at),
                result_refs=[item.id for item in results],
            )
            raise
        if isinstance(complete, Complete):
            status = complete.status
        elif results or evidence:
            status = "partial"
        analysis = research = None
        observations = [*evidence, *results]
        if assignment.assignee == "data_analyst":
            narrative = complete.analysis if isinstance(complete, Complete) else None
            if narrative or not observations or any(not isinstance(item.value, AnalysisResult) for item in observations):
                analysis = assemble_analysis(csv.source, observations, narrative)
        else:
            narrative = complete.research if isinstance(complete, Complete) else ResearchNarrative(
                findings=[], hypotheses=[],
                gaps=[f"Исследователь не вернул проверенные выводы до завершения сессии ({reason})."],
            )
            research = _research_report(narrative, observations)
        result = ChildResult(
            parent_id=parent.parent_id, session_id=child_id, assignment=assignment,
            status=status, reason=reason,
            summary=complete.summary if isinstance(complete, Complete) else None,
            results=results, analysis=analysis, research=research,
        )
        child.record(
            "child_finished", status=result.status, reason=reason, summary=result.summary,
            result_refs=[item.id for item in results], duration_ms=_elapsed_ms(started_at),
        )
        return result

    def _drive(
        self, session: _Session, handlers: dict[str, Callable], results: list[ToolResult] | None = None,
        *, full_report: bool = False, evidence: tuple[ToolResult, ...] = (),
    ) -> tuple[BaseModel | None, Status, str]:
        calls = failures = consecutive_timeouts = 0
        for step in range(1, self.limits.model_steps + 1):
            call = None
            tool_duration_ms = None
            completion_required = session.child_id is not None and (
                step == self.limits.model_steps or calls >= self.limits.tool_calls
            )
            try:
                raw = self._call_model(session, step, completion_required=completion_required)
                consecutive_timeouts = 0
                raw = _json_response(raw)
                action = (
                    CHILD_ACTION.validate_json(raw) if session.child_id else ToolCall.model_validate_json(raw)
                )
                if isinstance(action, Complete):
                    observations = [*evidence, *(results or [])]
                    if session.role == "data_analyst":
                        self._validate_analysis(action, observations, full_report)
                    else:
                        self._validate_research(action, observations, full_report)
                    session.record("decision", step=step, action="complete", rationale=action.rationale)
                    return action, action.status, "completed"
                json.dumps(action.arguments, allow_nan=False)
                call = action
                if calls >= self.limits.tool_calls:
                    raise _ToolLimit
                if completion_required:
                    self._record_tool(session, call, step, "limit", error="completion_required")
                    return None, "limit", "model_step_limit"
                calls += 1
                session.record("tool_started", step=step, tool=call.tool)
                tool_started_at = perf_counter()
                try:
                    result = dispatch(session.role, call, handlers)
                finally:
                    tool_duration_ms = _elapsed_ms(tool_started_at)
            except _ToolLimit:
                self._record_tool(session, call, step, "limit", error="tool_limit")
                return None, "limit", "tool_limit"
            except KeyboardInterrupt:
                if tool_duration_ms is not None:
                    self._record_tool(
                        session, call, step, "error", error="KeyboardInterrupt", duration_ms=tool_duration_ms,
                    )
                raise
            except WebToolError as error:
                feedback = {"error": error.code}
                if error.http_status is not None:
                    feedback["http_status"] = error.http_status
                self._record_tool(session, call, step, "error", duration_ms=tool_duration_ms, **feedback)
                session.history.extend([
                    _message("assistant", call.model_dump(mode="json")),
                    _message("user", {"tool": call.tool, "status": "error", **feedback}),
                ])
                failures = 0
                continue
            except Exception as error:
                # SDK и валидатор могут включать HTTP-заголовки и исходные значения в тексты ошибок
                code = type(error).__name__.lstrip("_")
                feedback = {"error": code}
                if isinstance(error, _UnknownPageReference):
                    feedback["available_pages"] = error.available_pages
                if isinstance(error, ValidationError):
                    fields = (
                        ToolCall.model_fields.keys() | Complete.model_fields.keys() | Finding.model_fields.keys()
                        | ResearchNarrative.model_fields.keys() | WebFinding.model_fields.keys()
                    )
                    if call and call.tool in ROLES[session.role].tools:
                        tool = ROLES[session.role].tools[call.tool]
                        fields.update(tool.arguments.model_fields, tool.result.model_fields)
                    feedback["validation_issues"] = [
                        {
                            "field": next((part for part in reversed(issue["loc"]) if part in fields), None),
                            "type": issue["type"],
                        }
                        for issue in error.errors(include_input=False, include_context=False, include_url=False)[:5]
                    ]
                if call is None:
                    session.record("model_error", step=step, status="error", **feedback)
                    if isinstance(error, (APITimeoutError, TimeoutError)):
                        consecutive_timeouts += 1
                        if consecutive_timeouts >= 2:
                            return None, "limit", "model_timeout"
                    else:
                        consecutive_timeouts = 0
                    context = json.loads(session.history[-1]["content"])
                    context["previous_error"] = feedback
                    session.history[-1] = _message("user", context)
                else:
                    self._record_tool(session, call, step, "error", duration_ms=tool_duration_ms, **feedback)
                    session.history.extend([
                        _message("assistant", call.model_dump(mode="json")),
                        _message("user", {"status": "error", **feedback}),
                    ])
                failures += 1
                if failures > self.limits.retries:
                    return None, "limit", "retry_limit"
                continue

            failures = 0
            if results is not None:
                observation = ToolResult(id=uuid4().hex, tool=call.tool, value=result)
                results.append(observation)
                self._record_tool(
                    session, call, step, "ok", duration_ms=tool_duration_ms, result=observation.model_dump(mode="json"),
                )
                payload = observation.model_dump(mode="json")
            elif isinstance(result, ChildResult):
                self._record_tool(
                    session, call, step, result.status, child_id=result.session_id,
                    result_refs=[item.id for item in result.results], reason=result.reason, duration_ms=tool_duration_ms,
                )
                payload = _child_payload(result)
            else:
                payload = result.model_dump(mode="json")
                self._record_tool(session, call, step, "ok", result=payload, duration_ms=tool_duration_ms)
                return result, "ok", "finalized"
            session.history.extend([
                _message("assistant", call.model_dump(mode="json")),
                _message("user", {"tool": call.tool, "result": payload}),
            ])
        return None, "limit", "model_step_limit"

    @staticmethod
    def _validate_analysis(action: Complete, results: list[ToolResult], full_report: bool) -> None:
        if action.status == "ok" and not results:
            raise _EmptyChildResult
        if action.analysis is None:
            if full_report or any(not isinstance(item.value, AnalysisResult) for item in results):
                raise _AnalysisNarrativeRequired
            return
        report = assemble_analysis("", results, action.analysis)
        known_ids = {fact.id for fact in report.facts}
        if any(set(finding.fact_ids).difference(known_ids) for finding in action.analysis.findings):
            raise _UnknownFactReference
        if action.status == "ok" and full_report and (
            not action.analysis.findings or len({chart.kind for chart in report.charts}) < 2
        ):
            raise _IncompleteFullAnalysis

    @staticmethod
    def _validate_research(action: Complete, results: list[ToolResult], full_report: bool) -> None:
        if action.research is None:
            raise _ResearchNarrativeRequired
        report = _research_report(action.research, results)
        if action.status == "partial" and not report.gaps:
            raise _ResearchGapsRequired
        if action.status == "ok" and (not report.findings or (
            full_report and len({source.url for source in report.sources}) < 3
        )):
            raise _IncompleteResearch

    @staticmethod
    def _record_tool(
        session: _Session, call: ToolCall, step: int, status: Status, *, duration_ms: float | None = None, **details,
    ) -> None:
        if duration_ms is not None:
            details["duration_ms"] = duration_ms
        session.record(
            "tool", step=step, tool=call.tool, arguments=call.arguments, rationale=call.rationale,
            status=status, **details,
        )
