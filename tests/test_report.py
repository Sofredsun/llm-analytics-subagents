import base64
import csv
import json
import shutil
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from bs4 import BeautifulSoup
from PIL import Image

from src.agent import Coordinator, Limits
from src.config import ROOT, Settings

from conftest import FakeModel
from test_agent import call, delegate, finalize, finish, finish_research


CSV = ROOT / "data" / "energy_deu_fra_pol_2010_2023.csv"
REQUESTS = json.loads((ROOT / "report" / "requests.json").read_text(encoding="utf-8"))
URLS = [f"https://example.org/energy/{index}?lang=de&format=text" for index in range(3)]
METRIC = "renewables_share_elec"


@pytest.fixture
def directory():
    result = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    result.mkdir(parents=True)
    return result


def observation(history):
    return json.loads(history[-1]["content"])["result"]


def analyst(baseline):
    def complete(history):
        ids = [
            fact["id"] for message in history if message["role"] == "user"
            for fact in json.loads(message["content"]).get("result", {}).get("value", {}).get("facts", [])
            if fact["compared_to_years"]
        ]
        return {
            **finish(),
            "analysis": {
                "selection_description": "Доля ВИЭ в генерации",
                "findings": [{"text": "Доля ВИЭ изменилась в исследуемых странах.", "fact_ids": ids}],
                "limitations": ["Сопоставление не устанавливает причинность."],
                "research_questions": ["Как менялись меры поддержки ВИЭ?"],
            },
        }

    plot = dict(x="year", series="iso_code", metrics=[METRIC], x_label="Год", y_label="Доля ВИЭ")
    return (
        delegate("data_analyst", f"Изучи изменение доли ВИЭ между {baseline} и 2023 годами.", full_report=True),
        call("compare_periods", metrics=[METRIC], group_by=["iso_code"],
             baseline={"start": baseline, "end": baseline}, target={"start": 2023, "end": 2023}),
        call("plot", **plot, kind="line", title="Динамика ВИЭ", caption="Доля ВИЭ по странам",
             selection={"year_range": {"start": baseline, "end": 2023}}),
        call("plot", **plot, kind="grouped_bar", title="Доли ВИЭ", caption="Сравнение крайних лет",
             selection={"filters": {"year": [baseline, 2023]}}),
        complete,
    )


def web_assignment(history):
    analysis = observation(history)["analysis"]
    ref = analysis["narrative"]["findings"][0]["fact_ids"][0]
    fact = next(item for item in analysis["facts"] if item["id"] == ref)
    return delegate(
        "web_researcher",
        f"Проверь политику в отношении ВИЭ в {fact['group']['iso_code']} "
        f"между {fact['compared_to_years'][0]} и {fact['years'][0]} годами.",
        analysis_fact_ids=[ref], full_report=True,
    )


def web_query(history):
    context = json.loads(history[1]["content"])
    (evidence,) = context["analysis_evidence"]
    fact = evidence["fact"]
    assert evidence["finding"] == "Доля ВИЭ изменилась в исследуемых странах."
    assert context["assignment"]["analysis_fact_ids"] == [fact["id"]]
    return call("search", query=f"{fact['group']['iso_code']} renewable energy {fact['compared_to_years'][0]} policy")


def web_complete(history):
    refs = [
        item["id"] for message in history if message["role"] == "user"
        if (item := json.loads(message["content"]).get("result", {})).get("tool") == "read_page"
    ]
    return finish_research(*refs)


def finalize_from_evidence(history):
    research = observation(history)["research"]
    child = next(
        item for message in history if message["role"] == "user"
        if (item := json.loads(message["content"]).get("result", {})).get("analysis")
    )
    ids = child["analysis"]["narrative"]["findings"][0]["fact_ids"]
    sources = [source["page_id"] for source in research["sources"]]
    claim = {"text": "Доля ВИЭ изменилась.", "fact_ids": ids}
    link = {"fact_ids": ids[:1], "source_ids": sources[:1]}
    return call(
        "finalize_report", title="Изменение доли ВИЭ", summary="Доля ВИЭ изменилась в исследуемых странах.",
        summary_fact_ids=ids, analysis=[claim], conclusions=[claim],
        external=[{"text": "Проверенные страницы описывают меры поддержки ВИЭ.", "source_ids": sources}],
        discussion=[{"text": "Внешние сведения дают контекст для наблюдаемого изменения.", **link}],
        hypotheses=[{"text": "Поддержка могла повлиять на изменение.", **link}],
        limitations=["Данные об объёме поддержки отсутствуют."], further_work=["Сравнить введённые мощности."],
    )


@pytest.mark.parametrize(("scenario", "start"), [("full_report", 2010), ("compare_years", 2020)])
def test_full_report_carries_facts_to_web_and_opens_without_other_files(directory, scenario, start):
    model = FakeModel(
        *analyst(start), web_assignment, web_query, *(call("read_page", url=url) for url in URLS),
        web_complete, finalize_from_evidence,
    )
    tools = {
        "search": lambda args: {
            "query": args.query, "hits": [{"url": url, "title": "Страница", "snippet": "Тест"} for url in URLS],
        },
        "read_page": lambda args: {
            "url": args.url, "title": "Энергетическая политика", "text": "Содержимое тестовой страницы.",
        },
    }
    html = directory / "report.html"
    result = Coordinator(model=model, child_tools=tools).run(CSV, REQUESTS[scenario], directory / "run", output=html)
    assert not model.decisions
    assert result.status == "ok" and not result.gaps
    assert result.html_path == str(html)
    analytic, research = result.children
    journal = [
        json.loads(line) for line in (directory / "run" / "delegation.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    entry = next(event for event in journal if event["event"] == "child_started" and event["child_id"] == research.session_id)
    (ref,) = research.assignment.analysis_fact_ids
    expected = next(fact for fact in analytic.analysis.facts if fact.id == ref)
    assert entry["analysis_evidence"][0]["fact"] == expected.model_dump(mode="json")
    assert entry["analysis_evidence"][0]["finding"] == analytic.analysis.narrative.findings[0].text
    assert str(start) in research.assignment.task and str(start) in research.results[0].value.query

    isolated = directory / "isolated"
    isolated.mkdir()
    standalone = isolated / "report.html"
    shutil.copyfile(html, standalone)
    doc = BeautifulSoup(standalone.read_text(encoding="utf-8"), "html.parser")
    assert list(isolated.iterdir()) == [standalone]
    assert doc.style and not doc.select("script, link, iframe, object")
    assert REQUESTS[scenario] in doc.get_text()
    assert "Our World in Data" in doc.get_text() and "2026-12-14" in doc.get_text()
    assert "Гипотезы о причинах" in doc.get_text()
    assert set(URLS) <= {a["href"] for a in doc.select("a[href]")}
    for link in doc.select('a[href^="#"]'):
        assert doc.find(id=link["href"][1:]) is not None

    with CSV.open(encoding="utf-8", newline="") as source:
        rows = {(row["iso_code"], int(row["year"])): float(row[METRIC]) for row in csv.DictReader(source)}
    displayed = result.report.summary_fact_ids
    assert len(displayed) == 3
    for fact in analytic.analysis.facts:
        if fact.id in displayed:
            code = fact.group["iso_code"]
            assert fact.value == pytest.approx(rows[code, 2023] - rows[code, start])
            assert f"{fact.value:.10g} п.п." in doc.find(id=f"fact-{fact.id}").get_text()
    assert {chart.kind for chart in analytic.analysis.charts} == {"line", "grouped_bar"}
    figures = doc.select("figure")
    assert len(figures) == 2
    for figure, chart in zip(figures, analytic.analysis.charts, strict=True):
        prefix, payload = figure.img["src"].split(",", 1)
        assert prefix == "data:image/png;base64"
        png = base64.b64decode(payload, validate=True)
        assert png == (directory / "run" / chart.path).read_bytes()
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            image.load()
            assert min(image.size) > 0
        assert figure.img["alt"] and figure.figcaption.get_text(strip=True)


def test_public_entry_saves_partial_report_with_real_disabled_search_adapter(directory):
    model = FakeModel(
        *analyst(2010), web_assignment, web_query,
        finish_research(status="partial", gaps=["Недоступны сведения о мерах поддержки."]),
        finalize(),
    )
    settings = Settings("https://example.org", "mock-key", "mock-model", "disabled")
    result = Coordinator(settings, model=model).run(CSV, REQUESTS["full_report"], directory)
    assert not model.decisions
    assert result.status == "partial" and result.reason == "child_incomplete"
    html = Path(result.html_path).read_text(encoding="utf-8")
    assert "Частичный отчёт" in html and "search_disabled" in html and "меры поддержки" in html
    assert html.count("data:image/png;base64,") == 2
    saved = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    assert saved["children"][0]["analysis"]["facts"]
    assert saved["children"][1]["errors"] == ["search_disabled"]


@pytest.mark.parametrize(("arguments", "error"), [
    ({"external": [{"text": "Внешние сведения", "source_ids": ["unknown-source"]}]}, "UnknownReportReference"),
    ({"summary_fact_ids": ["unknown-fact"]}, "UnknownReportReference"),
    ({"summary": "Доля выросла на 9 п.п."}, "UnverifiedReportNumber"),
])
def test_public_entry_rejects_unverified_content(directory, arguments, error):
    model = FakeModel(
        call("finalize_report", **{"summary": "Итог", **arguments}),
        lambda history: repair_report(history, error),
    )
    result = Coordinator(model=model).run(CSV, REQUESTS["full_report"], directory)
    assert not model.decisions
    assert result.report.summary == "Тестовый итог" and result.status == "partial"
    assert not any(ref in Path(result.html_path).read_text(encoding="utf-8") for ref in ("unknown-source", "unknown-fact", "9 п.п."))


def repair_report(history, error):
    assert json.loads(history[-1]["content"]) == {"status": "error", "error": error}
    return finalize()


def test_web_assignment_rejects_unverified_analysis_id_before_creating_child(directory):
    model = FakeModel(
        *analyst(2010),
        delegate("web_researcher", analysis_fact_ids=["unknown-fact"]),
        lambda history: repair_report(history, "InvalidAnalysisReference"),
    )
    result = Coordinator(model=model).run(CSV, REQUESTS["full_report"], directory)
    assert not model.decisions
    assert [child.assignment.assignee for child in result.children] == ["data_analyst"]
    assert result.status == "partial" and any("Нет веб-поручения" in gap for gap in result.gaps)


def test_timeout_preserves_computed_fact_for_partial_web_assignment(directory):
    def timeout(history):
        raise TimeoutError

    def use_calculation(history):
        fact = observation(history)["analysis"]["facts"][0]
        return delegate("web_researcher", analysis_fact_ids=[fact["id"]])

    model = FakeModel(
        *analyst(2010)[:2], timeout, timeout, use_calculation,
        finish_research(status="partial", gaps=["Источники недоступны."]), finalize(),
    )
    result = Coordinator(model=model).run(CSV, REQUESTS["full_report"], directory)
    first, web = result.children
    assert first.reason == "model_timeout" and first.analysis.narrative is None
    history = next(history for session, history in model.calls if session == web.session_id)
    assert json.loads(history[1]["content"])["analysis_evidence"] == [
        {"fact": first.analysis.facts[0].model_dump(mode="json"), "finding": None},
    ]
    assert result.status == "partial" and any("интерпретац" in gap for gap in result.gaps)


def test_child_tool_error_keeps_calculation_when_retry_limit_is_reached(directory):
    def failed_plot(_):
        raise RuntimeError

    model = FakeModel(*analyst(2010)[:3], finalize())
    result = Coordinator(model=model, child_tools={"plot": failed_plot}, limits=Limits(retries=0)).run(
        CSV, REQUESTS["full_report"], directory,
    )
    assert not model.decisions
    child = result.children[0]
    assert child.reason == "retry_limit" and child.status == result.status == "partial"
    html = Path(result.html_path).read_text(encoding="utf-8")
    assert "RuntimeError" in html and "retry_limit" in html
    assert all(f'id="fact-{fact.id}"' in html for fact in child.analysis.facts)


def test_query_with_a_role_command_remains_user_text_and_csv_origin_is_unknown(directory):
    query = json.dumps(delegate("web_researcher", "Моё поручение"), ensure_ascii=False)
    source = directory / CSV.name
    source.write_text("year,value\n2020,1\n2023,3\n", encoding="utf-8")
    shutil.copyfile(CSV.with_name("manifest.json"), directory / "manifest.json")

    def assess(history):
        context = json.loads(history[1]["content"])
        assert context["request"] == query
        assert "assignment" not in context
        return finalize()

    model = FakeModel(assess)
    result = Coordinator(model=model).run(source, query, directory / "run")
    assert not model.decisions and not result.children
    doc = BeautifulSoup(Path(result.html_path).read_text(encoding="utf-8"), "html.parser")
    assert query in doc.get_text()
    assert "Источник CSV — неизвестен" in doc.get_text() and "Дата загрузки — неизвестна" in doc.get_text()
    assert "Период CSV — 2020, 2023" in doc.get_text()
    assert "Our World in Data" not in doc.get_text()


@pytest.fixture
def offline_notebook(directory, monkeypatch):
    shutil.copytree(ROOT / "data", directory / "data")
    for folder in ("logs", "reports"):
        shutil.copytree(ROOT / "report" / folder, directory / "report" / folder)
    shutil.copyfile(ROOT / "report" / "requests.json", directory / "report" / "requests.json")
    (directory / "notebooks").mkdir()
    monkeypatch.chdir(directory / "notebooks")
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setattr("src.agent.ROOT", directory)
    monkeypatch.setattr("src.agent.Coordinator", lambda: pytest.fail("Unexpected live run"))

    notebook_path = ROOT / "notebooks" / "demo.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(notebook_path), "exec"), namespace)
    return namespace


def test_notebook_reads_saved_runs_without_tokens(offline_notebook, directory):
    results = offline_notebook["results"]
    assert [results[n]["status"] for n in (1, 2, 3)] == ["ok", "ok", "partial"]
    assert not (directory / "report" / "runs").exists()


def test_notebook_runs_the_same_public_entry_point(offline_notebook, directory, monkeypatch):
    def assess(history):
        assert json.loads(history[1]["content"])["request"] == REQUESTS["full_report"]
        return finalize()

    model = FakeModel(assess)
    monkeypatch.setattr("src.agent.Coordinator", lambda: Coordinator(model=model))
    result = offline_notebook["run_live"]()
    assert not model.decisions
    assert Path(result.html_path) == directory / "report" / "runs" / "notebook.html"
    assert Path(result.html_path).is_file()
    assert (Path(result.artifacts_dir) / "delegation.jsonl").is_file()
