import json

from src.agent import Limits
from src.config import Settings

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


def test_model_selects_repeated_roles_and_passes_analysis_to_next_assignment(run_fake):
    def followup(history):
        analysis = json.loads(history[-1]["content"])["result"]["results"][0]
        return delegate(
            "web_researcher", "Найди сведения об угольной генерации DEU в 2020 году.",
            result_refs=[analysis["id"]], inputs={"coal_share_elec": 23.4},
        )

    result, calls, events = run_fake(
        delegate("data_analyst", "Первое поручение"), call("analyze", **PLAN), finish("Доля 23.4%."),
        followup, call("search", query="DEU coal 2020"), call("read_page", url="https://example.org/"),
        finish(), delegate("data_analyst", "Новое поручение"), call("analyze", **PLAN), finish(),
        finalize(),
    )
    first, web, second = result.children
    assert result.status == "ok"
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
    assert web_context["referenced_results"] == [first.results[0].model_dump(mode="json")]
    web_start = next(
        event for event in events
        if event["event"] == "child_started" and event["child_id"] == web.session_id
    )
    assert web_start["referenced_results"] == web_context["referenced_results"]
    assert all(event["parent_id"] == result.parent_id for event in events)
    assert all(event["rationale"] for event in events if event["event"] == "tool")


def test_denied_tool_is_reported_to_coordinator(run_fake):
    result, _, events = run_fake(
        delegate("data_analyst"), call("search", query="foreign tool"), finalize(),
        limits=Limits(retries=0),
    )
    assert not result.children[0].results
    assert result.status == "partial"
    assert "ToolDenied" in [event.get("error") for event in events]


def test_model_step_limit_preserves_observations(run_fake):
    result, _, events = run_fake(
        delegate("data_analyst"), call("analyze", **PLAN), call("analyze", **PLAN), finalize(),
        limits=Limits(tool_calls=2, model_steps=2),
    )
    child = result.children[0]
    assert child.reason == "model_step_limit"
    assert len(child.results) == 2
    assert result.status == "partial"
    assert events[-1]["reason"] == "child_incomplete"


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


def test_model_can_finalize_without_any_child(run_fake):
    result, calls, _ = run_fake(finalize())
    assert result.status == "ok"
    assert not result.children
    assert len(calls) == 1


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
    assert result.status == "ok"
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


def test_failed_tool_keeps_observation_and_journal_scrubs_secrets(run_fake):
    def unavailable(arguments):
        raise RuntimeError("Authorization: Bearer secret-in-exception")

    result, _, events = run_fake(
        delegate("web_researcher", inputs={"Authorization": "hidden-header", "context": "fake-api-key"}),
        call("search", query="flag fake-api-key"), call("read_page", url="https://example.org/"), finalize(),
        tools={"read_page": unavailable}, limits=Limits(retries=0),
        settings=Settings("https://example.org", "fake-api-key", "fake-model", "disabled"),
    )
    child = result.children[0]
    assert child.status == "partial"
    assert len(child.results) == 1
    assert "RuntimeError" in [event.get("error") for event in events]
    log = json.dumps(events, ensure_ascii=False)
    for secret in ("Authorization", "fake-api-key", "secret-in-exception", "hidden-header"):
        assert secret not in log
    assert "[redacted]" in log
