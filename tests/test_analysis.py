import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from PIL import Image

from conftest import FakeModel
from src.agent import Coordinator, Limits
from src.analysis import CsvAnalysis
from src.config import ROOT
from src.schema import AggregateRequest, CompareRequest, InspectRequest, PlotRequest, Selection, YearRange
from test_agent import call, delegate, finalize

CSV = ROOT / "data" / "energy_deu_fra_pol_2010_2023.csv"
SHARE = "renewables_share_elec"


@pytest.fixture
def analyst():
    frame = pd.DataFrame({
        "country": ["Alpha"] * 4 + ["Beta"] * 4 + ["Gamma"] * 3,
        "iso_code": ["AAA"] * 4 + ["BBB"] * 4 + ["CCC"] * 3,
        "year": [2017, 2018, 2019, 2020] * 2 + [2017, 2018, 2020],
        SHARE: [10, 20, 30, 40, 70, 60, 45, 35, 50, None, 5],
        "electricity_generation": [100, 100, 150, 150, 80, 80, 80, 80, None, None, None],
    })
    return CsvAnalysis(frame, "known.csv")


def test_inspect_filter_and_aggregate_known_values(analyst):
    inspected = analyst.inspect(InspectRequest(sample_size=2))
    assert inspected.row_count == 11
    assert inspected.years == [2017, 2018, 2019, 2020]
    assert inspected.countries[2] == {"country": "Gamma", "iso_code": "CCC"}
    share_profile = next(column for column in inspected.columns if column.name == SHARE)
    assert (share_profile.dtype, share_profile.missing, share_profile.unit) == ("float64", 1, "%")
    assert [row[SHARE] for row in inspected.sample] == [10, 20]

    selection = Selection(filters={"iso_code": ["AAA", "CCC"], "year": [2018, 2019]})
    results = analyst.aggregate(AggregateRequest(
        selection=selection, metrics=[SHARE, "electricity_generation"], group_by=["iso_code"],
        statistic="mean", sample_size=3,
    ))
    assert results.calculation.coverage.row_count == 3
    assert results.calculation.coverage.missing_values[SHARE] == 1
    assert [row[SHARE] for row in results.sample] == [20, 30, None]
    assert [(fact.metric, fact.value, fact.unit, fact.years) for fact in results.facts] == [
        (SHARE, 25, "%", [2018, 2019]), ("electricity_generation", 125, "ТВт·ч", [2018, 2019]),
    ]
    result = analyst.aggregate(AggregateRequest(
        selection=Selection(filters={"iso_code": ["CCC"]}),
        metrics=["electricity_generation"], statistic="sum",
    ))
    assert result.facts == []
    assert result.calculation.coverage.missing_values == {"electricity_generation": 3, "iso_code": 0}


def test_compare_known_periods_ranks_within_units_and_reports_incomplete_data(analyst):
    result = analyst.compare(CompareRequest(
        selection=Selection(year_range=YearRange(start=2017, end=2020)),
        metrics=[SHARE, "electricity_generation"], group_by=["iso_code"],
        baseline=YearRange(start=2017, end=2018), target=YearRange(start=2019, end=2020),
    ))
    changes = [fact for fact in result.facts if fact.compared_to_years]
    shares = [fact for fact in changes if fact.unit == "п.п."]
    assert [(fact.group["iso_code"], fact.value, fact.rank) for fact in shares] == [
        ("BBB", -25, 1), ("AAA", 20, 2),
    ]
    assert [(fact.value, fact.rank) for fact in changes if fact.unit == "ТВт·ч"] == [(50, 1), (0, 2)]
    assert (shares[0].compared_to_years, shares[0].years) == ([2017, 2018], [2019, 2020])
    assert [(fact.value, fact.unit) for fact in result.facts if fact.metric == SHARE
            and fact.group == {"iso_code": "BBB"} and not fact.compared_to_years] == [(65, "%"), (40, "%")]
    share_gaps = [gap for gap in result.gaps if gap.metric == SHARE]
    assert [(gap.group["iso_code"], gap.period, gap.missing_years, gap.missing_values)
            for gap in share_gaps] == [("CCC", "baseline", [2018], 1), ("CCC", "target", [2019], 0)]
    assert len({fact.id for fact in result.facts}) == len(result.facts)


def test_unknown_columns_empty_selection_and_non_owid_csv(analyst):
    available = analyst.aggregate(AggregateRequest(metrics=[SHARE, "unknown"]))
    assert available.calculation.coverage.missing_columns == ["unknown"]
    assert available.facts[0].metric == SHARE

    missing = analyst.compare(CompareRequest(
        selection=Selection(filters={"iso_code": ["ESP"]}),
        metrics=[SHARE], baseline=YearRange(start=2010, end=2010), target=YearRange(start=2030, end=2030),
    ))
    assert missing.calculation.coverage.row_count == 0
    assert missing.calculation.coverage.missing_years == [2010, 2030]
    assert missing.calculation.coverage.unavailable_values == {"iso_code": ["ESP"]}
    assert not missing.facts and missing.limitations

    generic = CsvAnalysis(pd.DataFrame({"region": ["North", "North", "South"], "sales": [2, 4, 1]}), "sales.csv")
    assert generic.profile()["countries"] == []
    result = generic.aggregate(AggregateRequest(
        metrics=["sales"], group_by=["region"], statistic="sum", units={"sales": "EUR"},
    ))
    assert [(fact.group["region"], fact.value, fact.unit) for fact in result.facts] == [
        ("North", 6, "EUR"), ("South", 1, "EUR"),
    ]
    result = generic.compare(CompareRequest(
        metrics=["sales"], baseline=YearRange(start=2018, end=2018), target=YearRange(start=2019, end=2019),
    ))
    assert result.calculation.coverage.missing_columns == ["year"]


def test_missing_plot_data_creates_no_image(analyst):
    root = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    result = analyst.plot(PlotRequest(
        selection=Selection(filters={"iso_code": ["ZZZ"]}),
        kind="line", x="year", series="iso_code", metrics=[SHARE], title="Trend",
        x_label="Year", y_label="Share", caption="Annual values",
    ), root, "child")
    assert result.chart is None
    assert result.coverage.unavailable_values == {"iso_code": ["ZZZ"]}
    assert not root.exists()


def analysis_complete(*, status="ok", fact_ids=()):
    return {
        "action": "complete", "status": status, "summary": "Сравнение долей.",
        "rationale": "Проверил значения из инструментов.",
        "analysis": {
            "selection_description": "Франция и Польша за 2018–2023 годы.",
            "findings": [{"text": "Доля ВИЭ изменилась.", "fact_ids": list(fact_ids)}] if fact_ids else [],
            "limitations": [],
            "research_questions": ["Какие источники ВИЭ дали наибольший вклад?"],
        },
    }


def tool_value(history, tool):
    for item in history[2:]:
        message = json.loads(item["content"])
        if message.get("tool") == tool and "result" in message:
            return message["result"]["value"]
    pytest.fail(f"No result for {tool}")


def test_dispatch_returns_facts_and_two_plot_types_to_parent():
    root = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    selection = {"filters": {"iso_code": ["FRA", "POL"]}}
    plot = dict(x="year", series="iso_code", metrics=[SHARE], x_label="Год", y_label="Доля ВИЭ")

    def complete(history):
        last = json.loads(history[-1]["content"])["result"]
        if "assignment" in last:
            return finalize()
        result = tool_value(history, "compare_periods")
        return analysis_complete(fact_ids=[fact["id"] for fact in result["facts"] if fact["rank"]])

    def finish(history):
        child = json.loads(history[-1]["content"])["result"]
        analysis = child["analysis"]
        compare = next(item["value"] for item in child["results"] if item["tool"] == "compare_periods")
        assert "facts" not in compare
        assert set(compare["fact_ids"]) <= {fact["id"] for fact in analysis["facts"]}
        assert {chart["kind"] for chart in analysis["charts"]} == {"line", "grouped_bar"}
        assert len(analysis["calculations"]) == 3
        assert analysis["narrative"]["research_questions"]
        return finalize()

    model = FakeModel(
        delegate("data_analyst", full_report=True),
        call("inspect_csv", sample_size=1),
        call("aggregate", selection=selection, group_by=["iso_code"], metrics=[SHARE]),
        call("aggregate", selection=selection, group_by=["year"], metrics=[SHARE]),
        call("compare_periods", selection=selection, group_by=["iso_code"], metrics=[SHARE],
             baseline={"start": 2018, "end": 2018}, target={"start": 2023, "end": 2023}),
        call("plot", **plot, kind="line", title="Динамика ВИЭ", caption="Годовые значения",
             selection={**selection, "year_range": {"start": 2018, "end": 2023}}),
        call("plot", **plot, kind="grouped_bar", title="Два крайних года", caption="Сравнение двух стран",
             selection={"filters": {**selection["filters"], "year": [2018, 2023]}}),
        complete, finish,
    )
    result = Coordinator(model=model).run(CSV, "Сравнить доли ВИЭ Франции и Польши.", root)
    assert result.status == "partial"
    assert result.children[0].status == "ok"
    analysis = result.children[0].analysis
    for chart, rows in zip(analysis.charts, [12, 4], strict=True):
        assert chart.calculation.coverage.row_count == rows
        assert chart.unit == "%"
        image = root / Path(chart.path)
        assert image.parent == root / result.children[0].session_id
        with Image.open(image) as png:
            assert png.format == "PNG"
            assert png.size == (1350, 750)
    changes = {fact.group["iso_code"]: fact.value for fact in analysis.facts if fact.rank}
    assert changes == pytest.approx({"FRA": 7.132246, "POL": 14.946188})


def test_followup_analyst_can_cite_referenced_fact_and_reuse_chart():
    root = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    plot = dict(x="year", series="iso_code", metrics=[SHARE], x_label="Год", y_label="Доля ВИЭ")

    def delegate_followup(history):
        first = json.loads(history[-1]["content"])["result"]
        return delegate(
            "data_analyst", "Дополни анализ столбчатым графиком.", continuation_of=first["session_id"],
        )

    def complete_followup(history):
        references = json.loads(history[1]["content"])["referenced_results"]
        calculation = next(item["value"] for item in references if item["tool"] == "aggregate")
        return analysis_complete(fact_ids=[calculation["facts"][0]["id"]])

    def finish_or_record_failure(history):
        feedback = json.loads(history[-1]["content"]).get("previous_error")
        if feedback:
            return analysis_complete(status="partial")
        return finalize()

    model = FakeModel(
        delegate("data_analyst", full_report=True),
        call("aggregate", metrics=[SHARE]),
        call("plot", **plot, kind="line", title="Динамика ВИЭ", caption="Годовые значения"),
        lambda history: analysis_complete(
            status="partial", fact_ids=[tool_value(history, "aggregate")["facts"][0]["id"]],
        ),
        delegate_followup,
        call("plot", **plot, kind="grouped_bar", title="Доли ВИЭ", caption="Сравнение стран"),
        complete_followup, finish_or_record_failure, finalize(),
    )
    result = Coordinator(model=model).run(CSV, "Сравнить доли ВИЭ и построить два графика.", root)
    first, followup = result.children
    assert result.status == "partial" and followup.status == "ok"
    assert first.status == "partial"
    assert result.resolved_by == {first.session_id: followup.session_id}
    assert followup.analysis.facts == first.analysis.facts
    assert followup.analysis.narrative.findings[0].fact_ids == [first.analysis.facts[0].id]
    assert followup.analysis.charts[0] == first.analysis.charts[0]
    assert [chart.kind for chart in followup.analysis.charts] == ["line", "grouped_bar"]
    assert [item.tool for item in followup.results] == ["plot"]


def test_dispatch_rejects_invented_fact_and_requires_different_chart_types():
    root = ROOT / "tmp" / "pytest-runs" / uuid4().hex

    def with_real_fact(history):
        assert json.loads(history[-1]["content"])["previous_error"]["error"] == "UnknownFactReference"
        return analysis_complete(fact_ids=[tool_value(history, "aggregate")["facts"][0]["id"]])

    def partial(history):
        assert json.loads(history[-1]["content"])["previous_error"]["error"] == "IncompleteFullAnalysis"
        return analysis_complete(status="partial")

    plot = dict(
        kind="line", x="year", series="iso_code", metrics=[SHARE], x_label="Год",
        y_label="Доля ВИЭ", title="Динамика ВИЭ", caption="Годовые значения",
    )

    model = FakeModel(
        delegate("data_analyst", full_report=True),
        call("aggregate", metrics=[SHARE]),
        call("plot", **plot, selection={"filters": {"iso_code": ["FRA"]}}),
        call("plot", **plot, selection={"filters": {"iso_code": ["POL"]}}),
        analysis_complete(fact_ids=["invented-fact"]),
        with_real_fact, partial,
        finalize(),
    )
    result = Coordinator(model=model, limits=Limits()).run(CSV, "Сравнить доли ВИЭ.", root)
    assert result.status == result.children[0].status == "partial"
    assert len(result.children[0].analysis.facts) == 1
    assert [chart.kind for chart in result.children[0].analysis.charts] == ["line", "line"]


def test_unavailable_country_and_year_return_partial_result_to_parent():
    root = ROOT / "tmp" / "pytest-runs" / uuid4().hex
    completion = analysis_complete(status="partial")
    completion["analysis"]["selection_description"] = "Испания в 2050 году."
    model = FakeModel(
        delegate("data_analyst"),
        call("aggregate", selection={"filters": {"iso_code": ["ESP"], "year": [2050]}}, metrics=[SHARE]),
        completion, finalize(),
    )
    result = Coordinator(model=model).run(CSV, "Определить долю ВИЭ в Испании в 2050 году.", root)
    analysis = result.children[0].analysis
    assert result.status == "partial"
    assert analysis.calculations[0].coverage.unavailable_values == {"iso_code": ["ESP"], "year": [2050]}
    assert not analysis.facts and not analysis.charts
    assert analysis.limitations
