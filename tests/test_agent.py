import json
import sys
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from src import cli
from src.agent import Coordinator, Limits
from src.config import ROOT, Settings
from src.web import WebToolError

PLAN = {
    "iso_codes": ["DEU"], "years": [2020], "metrics": ["coal_share_elec"],
    "chart_metric": "coal_share_elec",
}


def call(tool, **arguments):
    return {
        "action": "call_tool", "tool": tool, "arguments": arguments,
        "rationale": "Тестовое обоснование выбора.",
    }


def delegate(assignee, task="Тестовое поручение", **inputs):
    return call("delegate", assignee=assignee, task=task, expected_result="Тестовый ответ", **inputs)


def finish(summary="Тестовый ответ"):
    return {"action": "complete", "status": "ok", "summary": summary, "rationale": "Данные получены."}


def finalize():
    return call("finalize_report", summary="Тестовый итог")


def finish_research(*page_ids, status="ok", gaps=()):
    finding = {"text": "Тестовый факт", "relevance": "Относится к исследуемому периоду", "page_ids": page_ids}
    return {**finish(), "status": status, "research": {
        "findings": [finding] if page_ids else [], "hypotheses": [], "gaps": gaps,
    }}


def last_result_id(history):
    return json.loads(history[-1]["content"])["result"]["id"]


def test_model_selects_repeated_roles_and_passes_analysis_to_next_assignment(run_fake):
    inputs = {"country": "DEU", "metric": "coal_share_elec", "period": [2019, 2020], "change_pp": -4.8}

    def followup(history):
        analysis = json.loads(history[-1]["content"])["result"]["results"][0]
        return delegate(
            "web_researcher", "Найди сведения об угольной генерации DEU в 2020 году.",
            result_refs=[analysis["id"]], inputs=inputs,
        )

    result, calls, events = run_fake(
        delegate("data_analyst", "Первое поручение"), call("analyze", **PLAN), finish("Доля 23.4%."),
        followup, call("search", query="DEU coal 2020"), call("read_page", url="https://example.org/"),
        lambda history: finish_research(last_result_id(history)),
        delegate("data_analyst", "Новое поручение"), call("analyze", **PLAN), finish(),
        finalize(),
    )
    first, web, second = result.children
    assert result.status == "partial"
    assert [child.status for child in result.children] == ["ok"] * 3
    assert len({result.parent_id, first.session_id, web.session_id, second.session_id}) == 4
    histories = {session: history for session, history in reversed(calls)}
    for child in result.children:
        assert child.parent_id == result.parent_id
        history = histories[child.session_id]
        assert len(history) == 2
        assert "Пользовательская цель" not in history[1]["content"]
    assert "Первое поручение" not in histories[second.session_id][1]["content"]
    assert "Ты аналитик данных" in histories[first.session_id][0]["content"]
    web_history = histories[web.session_id]
    assert "Ты веб-исследователь" in web_history[0]["content"]
    web_context = json.loads(web_history[1]["content"])
    assert "csv_profile" not in web_context
    assert web_context["assignment"]["inputs"] == inputs
    assert web_context["referenced_results"] == [first.results[0].model_dump(mode="json")]
    web_start = next(
        event for event in events
        if event["event"] == "child_started" and event["child_id"] == web.session_id
    )
    assert web_start["referenced_results"] == web_context["referenced_results"]
    assert all(event["parent_id"] == result.parent_id for event in events)
    assert all(event["rationale"] for event in events if event["event"] == "tool")


def test_full_research_checks_references_and_number_of_opened_sources(run_fake):
    def assess_first_page(history):
        page_id = last_result_id(history)
        feedback = json.loads(history[-1]["content"])["previous_error"]
        assert feedback["available_pages"] == [{"page_id": page_id, "url": urls[0]}]
        return finish_research(page_id)

    def finish_with_all_pages(history):
        pages = []
        for message in history[1:]:
            if message["role"] == "user":
                observation = json.loads(message["content"]).get("result", {})
                if observation.get("tool") == "read_page":
                    pages.append(observation["id"])
        response = finish_research(*pages)
        response["research"]["hypotheses"] = [{
            "text": "Возможное объяснение", "relevance": "Совпадение по времени", "page_ids": [pages[0]],
        }]
        return response

    def read_page(request):
        return {"url": request.url, "title": "Тестовый источник", "text": "Текст", "published_on": "2020-02-01"}

    urls = [f"https://example.org/source-{index}?id={index}" for index in range(3)]
    result, _, events = run_fake(
        delegate("web_researcher", full_report=True), call("search", query="DEU coal"),
        call("read_page", url=urls[0]), finish_research("unknown-page"), assess_first_page,
        call("read_page", url=urls[1]), call("read_page", url=urls[2]), finish_with_all_pages, finalize(),
        tools={"read_page": read_page},
    )
    child = result.children[0]
    assert result.status == "partial" and child.status == "ok"
    assert [event["error"] for event in events if event["event"] == "model_error"] == [
        "UnknownPageReference", "IncompleteResearch",
    ]
    sources = child.research.sources
    assert [str(source.url) for source in sources] == urls
    assert [source.page_id for source in sources] == [item.id for item in child.results if item.tool == "read_page"]
    assert all(source.published_on.isoformat() == "2020-02-01" for source in sources)
    assert child.research.hypotheses[0].page_ids == [sources[0].page_id]


def test_research_refines_empty_search_and_returns_gaps_after_timeout(run_fake):
    def refine(history):
        error = json.loads(history[-1]["content"])
        assert error == {"tool": "read_page", "status": "error", "error": "page_timeout"}
        return call("search", query="coal generation Germany 2020 official statistics")

    def timeout(_request):
        raise WebToolError("page_timeout")

    result, _, events = run_fake(
        delegate("web_researcher", links=["https://example.org/source"]),
        call("search", query="DEU coal 2020"), call("read_page", url="https://example.org/source"), refine,
        finish_research(status="partial", gaps=["Выдача пуста, страница из поручения не ответила вовремя."]),
        finalize(), tools={"read_page": timeout}, limits=Limits(retries=0),
    )
    child = result.children[0]
    assert result.status == child.status == "partial"
    assert child.reason == "completed"
    assert len(child.results) == 2
    assert child.research.gaps and not child.research.sources
    assert "page_timeout" in [event.get("error") for event in events]


def test_denied_tool_is_reported_to_coordinator(run_fake):
    result, _, events = run_fake(
        delegate("data_analyst"), call("search", query="foreign tool"), finalize(),
        limits=Limits(retries=0),
    )
    assert not result.children[0].results
    assert result.status == "partial"
    assert "ToolDenied" in [event.get("error") for event in events]


def test_last_child_step_is_reserved_for_completion(run_fake):
    result, _, events = run_fake(
        delegate("data_analyst"), call("analyze", **PLAN), call("analyze", **PLAN), finalize(),
        limits=Limits(tool_calls=2, model_steps=2),
    )
    child = result.children[0]
    assert child.reason == "model_step_limit"
    assert len(child.results) == 1
    assert any(event.get("error") == "completion_required" for event in events)
    assert result.status == "partial"
    assert events[-1]["reason"] == "child_incomplete"


@pytest.mark.parametrize(("steps", "analysis_calls"), [(2, 1), (5, 2)])
def test_model_is_told_to_complete_when_child_cannot_call_more_tools(run_fake, steps, analysis_calls):
    def complete(history):
        context = json.loads(history[-1]["content"])
        if context.get("completion_required"):
            return finish()
        return {**finish(), "status": "partial"}

    result, _, _ = run_fake(
        delegate("data_analyst"), *[call("analyze", **PLAN)] * analysis_calls, complete, finalize(),
        limits=Limits(tool_calls=2, model_steps=steps),
    )
    assert result.status == "partial" and result.children[0].status == "ok"


def test_tool_limit_preserves_observations_for_child_and_parent(run_fake):
    result, _, events = run_fake(
        delegate("data_analyst"), call("analyze", **PLAN), call("analyze", **PLAN), finalize(),
        limits=Limits(tool_calls=1),
    )
    assert result.children[0].reason == "tool_limit"
    assert len(result.children[0].results) == 1
    assert result.reason == "tool_limit"
    assert result.status == "partial"
    assert result.report is None
    assert events[-1]["reason"] == "tool_limit"


def test_model_can_finalize_without_any_child_as_partial(run_fake):
    result, calls, _ = run_fake(finalize())
    assert result.status == "partial"
    assert not result.children
    assert len(calls) == 1


def test_model_json_in_a_single_markdown_fence_is_validated(run_fake):
    action = json.dumps(finalize(), ensure_ascii=False)
    result, calls, events = run_fake(f"```json\n{action}\n```")
    assert result.status == "partial" and result.report.summary == "Тестовый итог"
    assert len(calls) == 1
    assert all(event["event"] != "model_error" for event in events)


def test_two_consecutive_timeouts_end_child_session_and_preserve_results(run_fake):
    def timeout(_history):
        raise TimeoutError

    result, _, events = run_fake(
        delegate("data_analyst"), call("analyze", **PLAN), timeout, timeout, finalize(),
    )
    child = result.children[0]
    assert child.status == "partial" and child.reason == "model_timeout"
    assert [item.tool for item in child.results] == ["analyze"]
    assert sum(event.get("error") == "TimeoutError" for event in events) == 2
    assert result.report.summary == "Тестовый итог"


def test_coordinator_can_repair_finalization_using_validation_details(run_fake):
    def repair(history):
        feedback = json.loads(history[-1]["content"])["previous_error"]
        if isinstance(feedback, dict) and {"field": "arguments", "type": "missing"} in feedback.get(
            "validation_issues", [],
        ):
            return finalize()
        return broken

    broken = {
        "action": "call_tool", "tool": "finalize_report", "rationale": "Данные получены.",
        "private-unknown-field": "private-model-output",
    }
    result, _, events = run_fake(
        delegate("data_analyst"), call("analyze", **PLAN), finish(), broken, repair,
    )
    assert result.status == "partial"
    assert result.report.summary == "Тестовый итог"
    error = next(event for event in events if event["event"] == "model_error")
    assert {"field": "arguments", "type": "missing"} in error["validation_issues"]
    assert "private-unknown-field" not in json.dumps(error)
    assert "private-model-output" not in json.dumps(error)


def test_argument_validation_and_retry_limit_preserve_a_successful_result(run_fake):
    result, _, events = run_fake(
        delegate("data_analyst"), call("analyze", **PLAN),
        call("analyze", years=[]), {"action": "bogus"}, finalize(),
        limits=Limits(retries=1),
    )
    child = result.children[0]
    assert child.status == "partial"
    assert child.reason == "retry_limit"
    assert len(child.results) == 1
    assert sum(event.get("error") == "ValidationError" for event in events) == 2


def test_unknown_result_reference_is_rejected_before_child_creation(run_fake):
    result, _, events = run_fake(
        delegate("web_researcher", result_refs=["nonexistent"]), finalize(),
    )
    assert not result.children
    assert "UnknownResultReference" in [event.get("error") for event in events]
    assert "child_started" not in [event["event"] for event in events]


def test_nonfinite_model_arguments_are_rejected_before_logging(run_fake):
    result, _, events = run_fake(
        delegate("web_researcher", inputs={"invalid": float("nan")}), finalize(),
    )
    assert not result.children
    assert "ValueError" in [event.get("error") for event in events]


def test_failed_tool_keeps_observation_and_journal_scrubs_secrets(run_fake, monkeypatch):
    monkeypatch.setenv("SREZAI_API_KEY", "  private-search-key  ")

    def unavailable(arguments):
        raise RuntimeError("Authorization: Bearer secret-in-exception")

    result, _, events = run_fake(
        delegate("web_researcher", inputs={"Authorization": "hidden-header", "context": "fake-api-key"}),
        call("search", query="flag fake-api-key private-search-key"),
        call("read_page", url="https://example.org/"), finalize(),
        tools={"read_page": unavailable}, limits=Limits(retries=0),
        settings=Settings("https://example.org", "fake-api-key", "fake-model", "disabled"),
    )
    child = result.children[0]
    assert child.status == "partial"
    assert len(child.results) == 1
    assert "RuntimeError" in [event.get("error") for event in events]
    log = json.dumps(events, ensure_ascii=False)
    for secret in ("Authorization", "fake-api-key", "secret-in-exception", "hidden-header", "private-search-key"):
        assert secret not in log
    assert "[redacted]" in log


def test_journal_times_model_calls_tools_and_sessions(run_fake, monkeypatch):
    now = 0.0
    monkeypatch.setattr("src.agent.perf_counter", lambda: now, raising=False)

    def delayed(decision, seconds):
        def respond(_history):
            nonlocal now
            now += seconds
            return decision
        return respond

    def model_timeout(_history):
        nonlocal now
        now += 0.8
        raise TimeoutError

    def search(arguments):
        nonlocal now
        now += 0.25
        return {"query": arguments.query, "hits": []}

    def unavailable(_request):
        nonlocal now
        now += 0.75
        raise WebToolError("page_timeout")

    result, _, events = run_fake(
        delayed(delegate("web_researcher"), 0.1),
        delayed(call("search", query="DEU coal"), 0.2),
        model_timeout,
        delayed(call("read_page", url="https://example.org/"), 0.3),
        delayed(finish_research(status="partial", gaps=["Страница недоступна."]), 0.4),
        delayed(finalize(), 0.5), tools={"search": search, "read_page": unavailable},
    )
    assert result.status == "partial"
    assert all(datetime.fromisoformat(event["timestamp"]).utcoffset() == timezone.utc.utcoffset(None) for event in events)
    timings = [event for event in events if event["event"] == "model_call"]
    assert [(event["status"], event["duration_ms"]) for event in timings] == [
        ("ok", 100), ("ok", 200), ("error", 800), ("ok", 300), ("ok", 400), ("ok", 500),
    ]
    tools = {event["tool"]: event for event in events if event["event"] == "tool"}
    assert tools["search"]["duration_ms"] == 250
    assert tools["read_page"]["duration_ms"] == 750
    assert tools["delegate"]["duration_ms"] == 2700
    assert next(event for event in events if event["event"] == "child_finished")["duration_ms"] == 2700
    assert events[-1]["event"] == "run_finished"
    assert events[-1]["duration_ms"] == 3300


def test_journal_times_interrupted_model_call_and_run(monkeypatch):
    now = 0.0
    monkeypatch.setattr("src.agent.perf_counter", lambda: now, raising=False)

    def interrupt(_session_id, _history):
        nonlocal now
        now += 2.5
        raise KeyboardInterrupt

    output_dir = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    csv = ROOT / "data" / "energy_deu_fra_pol_2010_2023.csv"
    with pytest.raises(KeyboardInterrupt):
        Coordinator(model=interrupt).run(csv, "Проанализируй данные.", output_dir)

    events = [json.loads(line) for line in (output_dir / "delegation.jsonl").read_text(encoding="utf-8").splitlines()]
    model_started = next(event for event in events if event["event"] == "model_started")
    model_finished = next(event for event in events if event["event"] == "model_call")
    assert model_started["step"] == model_finished["step"] == 1
    assert model_finished["status"] == "interrupted"
    assert model_finished["duration_ms"] == 2500
    assert events[-1]["event"] == "run_finished"
    assert events[-1]["reason"] == "interrupted"
    assert events[-1]["duration_ms"] == 2500


def test_followup_research_can_cite_pages_passed_by_coordinator(run_fake):
    urls = [f"https://example.org/source-{index}" for index in range(3)]

    def followup(history):
        previous = json.loads(history[-1]["content"])["result"]
        assert all("text" not in item["value"] for item in previous["results"])
        return delegate(
            "web_researcher", "Дополни исследование третьей страницей.", full_report=True,
            result_refs=[item["id"] for item in previous["results"]],
        )

    def end_followup(history):
        earlier = json.loads(history[1]["content"])["referenced_results"]
        return finish_research(*(item["id"] for item in earlier), last_result_id(history))

    def finalize_or_record_failure(history):
        feedback = json.loads(history[-1]["content"]).get("previous_error")
        if feedback:
            return finish_research(status="partial", gaps=["Не удалось сослаться на прочитанные страницы."])
        return finalize()

    result, _, events = run_fake(
        delegate("web_researcher"), call("read_page", url=urls[0]), call("read_page", url=urls[1]),
        lambda history: finish_research(last_result_id(history)),
        followup, call("read_page", url=urls[2]), end_followup, finalize_or_record_failure,
    )
    research = result.children[1]
    assert result.status == "partial" and research.status == "ok"
    assert [str(source.url) for source in research.research.sources] == urls
    assert [item.tool for item in research.results] == ["read_page"]
    assert all(item.value.text for item in result.children[0].results)
    assert all(event.get("error") != "UnknownPageReference" for event in events)


@pytest.mark.parametrize("unrelated_partial", [False, True])
def test_continuation_reuses_web_results_and_only_resolves_its_own_assignment(run_fake, unrelated_partial):
    urls = [f"https://example.org/recovery-{index}" for index in range(3)]
    original_task = "Проверь три внешних источника."

    def continue_research(history):
        previous = json.loads(history[-1]["content"])["result"]
        return delegate("web_researcher", "Подбери недостающий источник.", continuation_of=previous["session_id"])

    def complete_research(history):
        context = json.loads(history[1]["content"])
        assert context["original_assignment"]["task"] == original_task
        assert context["assignment"]["full_report"] is True
        pages = [item["id"] for item in context["referenced_results"] if item["tool"] == "read_page"]
        return finish_research(*pages, last_result_id(history))

    def read_last_search_hit(history):
        context = json.loads(history[1]["content"])
        search, = [item for item in context["referenced_results"] if item["tool"] == "search"]
        return call("read_page", url=search["value"]["hits"][-1]["url"])

    independent = [delegate("data_analyst"), {**finish(), "status": "partial"}] if unrelated_partial else []
    result, _, events = run_fake(
        *independent,
        delegate("web_researcher", original_task, full_report=True),
        call("search", query="Источники для проверки"),
        call("read_page", url=urls[0]),
        lambda history: finish_research(last_result_id(history), status="partial", gaps=["Два источника ещё нужны."]),
        continue_research, call("read_page", url=urls[1]),
        lambda history: finish_research(last_result_id(history), status="partial", gaps=["Нужен третий источник."]),
        continue_research, read_last_search_hit, complete_research, finalize(),
        tools={"search": lambda args: {
            "query": args.query, "hits": [{"title": "Материал", "url": url, "snippet": ""} for url in urls],
        }},
    )
    first, second, completed = result.children[-3:]
    assert result.status == "partial"
    assert result.reason == ("child_incomplete" if unrelated_partial else "report_incomplete")
    assert [first.status, second.status, completed.status] == ["partial", "partial", "ok"]
    assert [str(source.url) for source in completed.research.sources] == urls
    assert completed.assignment.result_refs == [*(item.id for item in first.results), second.results[0].id]
    assert result.resolved_by == {first.session_id: completed.session_id, second.session_id: completed.session_id}
    assert events[-1]["resolved_by"] == result.resolved_by


def test_cli_streams_progress_to_stderr_before_model_returns(monkeypatch, capsys):
    output_dir = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    csv = ROOT / "data" / "energy_deu_fra_pol_2010_2023.csv"
    seen_while_running = []

    def model(_session_id, _history):
        seen_while_running.append(capsys.readouterr())
        return json.dumps(finalize())

    monkeypatch.setattr(cli, "Coordinator", lambda **kwargs: Coordinator(model=model, **kwargs))
    html = output_dir / "test.html"
    monkeypatch.setattr(sys, "argv", [
        "src.cli", "--csv", str(csv), "--query", "Проанализируй данные.",
        "--output", str(html), "--output-dir", str(output_dir),
    ])
    cli.main()

    assert len(seen_while_running) == 1
    started = seen_while_running[0]
    assert started.out == ""
    assert "coordinator" in started.err and "запрос к модели" in started.err
    assert "delegation.jsonl" in started.err
    finished = capsys.readouterr()
    assert "finalize_report" in finished.err
    assert "partial (report_incomplete)" in finished.out
    assert str(html) in finished.out and html.is_file()
