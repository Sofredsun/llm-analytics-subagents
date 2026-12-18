import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .config import required_env
from .schema import AnalysisPlan, AnalysisResult, PageRequest, PageResult, SearchHit, SearchResult

METRIC_UNITS = {
    "electricity_generation": "ТВт·ч",
    "coal_share_elec": "%",
    "gas_share_elec": "%",
    "nuclear_share_elec": "%",
    "renewables_share_elec": "%",
}


def analyze(frame: pd.DataFrame, plan: AnalysisPlan, output_dir: Path) -> AnalysisResult:
    metrics = list(dict.fromkeys(plan.metrics))
    if set(metrics).difference(METRIC_UNITS) or set(metrics).difference(frame.columns):
        raise ValueError("Requested metrics must be available OWID electricity indicators.")
    if plan.chart_metric not in metrics:
        raise ValueError("The chart metric must be one of the selected metrics.")
    selected = frame.loc[
        frame["iso_code"].isin(plan.iso_codes) & frame["year"].isin(plan.years),
        ["iso_code", "year", *metrics],
    ].sort_values(["iso_code", "year"])
    pairs = pd.MultiIndex.from_frame(selected[["iso_code", "year"]])
    expected = pd.MultiIndex.from_product([set(plan.iso_codes), set(plan.years)])
    if len(expected.difference(pairs)) or pairs.has_duplicates:
        raise ValueError("The input CSV does not cover the requested countries and years.")

    figure = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for iso_code, rows in selected.groupby("iso_code"):
        values = rows.set_index("year")[plan.chart_metric].reindex(sorted(set(plan.years)))
        axes.plot(values.index, values, marker="o", label=iso_code)
    axes.set(title=plan.chart_metric, xlabel="Год", ylabel=METRIC_UNITS[plan.chart_metric])
    axes.legend()
    chart = output_dir / "energy.png"
    figure.savefig(chart)
    return AnalysisResult(
        chart=chart.name,
        rows=json.loads(selected.to_json(orient="records")),
        missing_values=selected[metrics].isna().sum().to_dict(),
    )


class SearchUnavailable(RuntimeError):
    pass


class PageReadingUnavailable(RuntimeError):
    pass


def read_page(request: PageRequest) -> PageResult:
    """Точка подключения транспорта чтения страниц на следующем этапе."""
    raise PageReadingUnavailable("Чтение страниц пока не подключено.")


def search(provider: str, query: str) -> SearchResult:
    if provider == "disabled":
        raise SearchUnavailable("Веб-поиск отключён для этого запуска.")
    if provider != "brave":
        raise ValueError(f"Unsupported search provider: {provider}")
    params = urlencode({"q": query, "count": 5})
    request = Request(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={"Accept": "application/json", "X-Subscription-Token": required_env("BRAVE_SEARCH_API_KEY")},
    )
    with urlopen(request, timeout=20) as response:
        payload = json.load(response)
    hits = [
        SearchHit(title=hit["title"], url=hit["url"], snippet=hit.get("description", ""))
        for hit in payload.get("web", {}).get("results", [])
    ]
    return SearchResult(query=query, hits=hits)
