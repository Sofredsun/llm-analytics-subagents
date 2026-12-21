import json
import math
from itertools import groupby
from pathlib import Path
from textwrap import fill
from uuid import uuid4

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .schema import (
    AggregateRequest, AnalysisNarrative, AnalystReport, Calculation, CalculationResult, Chart,
    ColumnProfile, CompareRequest, Coverage, CsvInspection, InspectRequest, NumericFact,
    PeriodGap, PlotRequest, PlotResult, Selection, ToolResult, YearRange,
)
from .tools import METRIC_UNITS


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", force_ascii=False, double_precision=15))


def _unit(metric: str, units: dict[str, str], statistic: str) -> str:
    if statistic == "count":
        return "наблюдений"
    if metric in METRIC_UNITS:
        return METRIC_UNITS[metric]
    if metric in units:
        return units[metric]
    if "_share_" in metric:
        return "%"
    return "ед. CSV"


def _year_column(frame: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(frame["year"], errors="coerce")
    return values.where(values.between(1, 9999) & values.mod(1).eq(0))


def _years(frame: pd.DataFrame) -> list[int]:
    if "year" not in frame:
        return []
    return sorted(int(year) for year in _year_column(frame).dropna().unique())


def _period_years(period: YearRange) -> range:
    return range(period.start, period.end + 1)


def _countries(frame: pd.DataFrame) -> list[dict]:
    keys = [key for key in ("country", "iso_code") if key in frame]
    if not keys:
        return []
    return _records(frame[keys].dropna(how="all").drop_duplicates().sort_values(keys))


class CsvAnalysis:
    def __init__(self, frame: pd.DataFrame, source: str):
        self.frame = frame
        self.source = source

    def profile(self) -> dict:
        return {
            "countries": _countries(self.frame),
            "years": _years(self.frame),
            "metrics": {
                column: _unit(column, {}, "mean") for column in self.frame
                if column in METRIC_UNITS or "_share_" in column
            },
        }

    def inspect(self, request: InspectRequest) -> CsvInspection:
        return CsvInspection(
            source=self.source, row_count=len(self.frame),
            columns=[
                ColumnProfile(
                    name=col, dtype=str(values.dtype), missing=int(values.isna().sum()),
                    unit=_unit(col, {}, "mean") if col in METRIC_UNITS or "_share_" in col else None,
                )
                for col, values in self.frame.items()
            ],
            countries=_countries(self.frame), years=_years(self.frame),
            sample=_records(self.frame.head(request.sample_size)),
        )

    def _select(
        self, selection: Selection, group_by: list[str], metrics: list[str],
        comparison_years: set[int] | None = None,
    ) -> tuple[pd.DataFrame, Coverage]:
        frame = self.frame
        required = set(selection.filters) | set(group_by)
        expected_years = set(comparison_years or ())
        if selection.year_range or comparison_years is not None:
            required.add("year")
        if selection.year_range and comparison_years is None:
            expected_years.update(_period_years(selection.year_range))
        missing_columns = sorted((required | set(metrics)).difference(frame))
        if required.difference(frame):
            frame = frame.iloc[:0]
        else:
            for column, allowed in selection.filters.items():
                values = _year_column(frame) if column == "year" else frame[column]
                matches = values.isin(allowed)
                if None in allowed:
                    matches |= frame[column].isna()
                frame = frame.loc[matches]
            if selection.year_range:
                frame = frame.loc[_year_column(frame).between(selection.year_range.start, selection.year_range.end)]
            if comparison_years is not None:
                frame = frame.loc[_year_column(frame).isin(comparison_years)]

        years = _years(frame)
        unavailable = {}
        for column, allowed in selection.filters.items():
            if column not in frame:
                continue
            values = _year_column(frame) if column == "year" else frame[column]
            absent = [
                value for value in allowed
                if not (frame[column].isna().any() if value is None else values.eq(value).any())
            ]
            if absent:
                unavailable[column] = absent
        checked = list(dict.fromkeys([*group_by, *metrics, *selection.filters]))
        if not checked:
            checked = list(frame.columns)
        missing = {
            column: int((_numeric(frame[column]) if column in metrics else frame[column]).isna().sum())
            for column in checked if column in frame
        }
        return frame, Coverage(
            selection=selection, row_count=len(frame), years=years,
            missing_years=sorted(expected_years.difference(years)), unavailable_values=unavailable,
            missing_columns=missing_columns, missing_values=missing,
        )

    def aggregate(self, request: AggregateRequest) -> CalculationResult:
        keys = list(dict.fromkeys(request.group_by))
        metrics = list(dict.fromkeys(request.metrics))
        frame, coverage = self._select(request.selection, keys, metrics)
        limitations = _limitations(coverage, metrics)
        calculation = Calculation(
            coverage=coverage, group_by=keys, metrics=metrics, statistic=request.statistic,
        )
        facts = []
        for group, rows in _groups(frame, keys) if metrics else ():
            for metric in metrics:
                if metric not in rows:
                    continue
                values = _numeric(rows[metric])
                value = _statistic(values, request.statistic)
                if value is not None:
                    observed = rows if request.statistic == "count" else rows.loc[values.notna()]
                    facts.append(_fact(request, metric, group, value, _years(observed)))
        if len(facts) > request.limit:
            limitations.append(f"Возвращено {request.limit} из {len(facts)} числовых фактов.")
        sample_size = request.sample_size or (5 if not metrics else 0)
        return CalculationResult(
            calculation=calculation, facts=facts[:request.limit],
            sample=_records(frame.head(sample_size)), limitations=limitations,
        )

    def compare(self, request: CompareRequest) -> CalculationResult:
        keys = list(dict.fromkeys(request.group_by))
        metrics = list(dict.fromkeys(request.metrics))
        baseline = list(_period_years(request.baseline))
        target = list(_period_years(request.target))
        frame, coverage = self._select(request.selection, keys, metrics, set(baseline + target))
        limitations = _limitations(coverage, metrics)
        calculation = Calculation(
            coverage=coverage, group_by=keys, metrics=metrics, statistic=request.statistic,
            baseline=request.baseline, target=request.target,
        )
        # Keep incomplete pairs for diagnostics and rank only differences with both periods covered.
        comparisons = []
        gaps = []
        for group, rows in _groups(frame, keys):
            years = _year_column(rows)
            for metric in metrics:
                if metric not in rows:
                    continue
                values = _numeric(rows[metric])
                facts = []
                for period_name, expected in (("baseline", baseline), ("target", target)):
                    observed = values.loc[years.isin(expected)]
                    valid_years = years.loc[years.isin(expected) & values.notna()]
                    missing_years = sorted(set(expected).difference(valid_years))
                    missing_values = int(observed.isna().sum())
                    if missing_years or missing_values:
                        gaps.append(PeriodGap(
                            metric=metric, group=group, period=period_name,
                            missing_years=missing_years, missing_values=missing_values,
                        ))
                        continue
                    value = _statistic(observed, request.statistic)
                    if value is not None:
                        facts.append(_fact(request, metric, group, value, expected))
                change = None
                if len(facts) == 2:
                    before, after = facts
                    delta = after.value - before.value
                    if math.isfinite(delta):
                        change = _fact(
                            request, metric, group, delta, target, compared_to_years=baseline,
                            unit="п.п." if before.unit == "%" else before.unit,
                        )
                comparisons.append((change, facts))
        ranked = sorted(
            (pair for pair in comparisons if pair[0] is not None),
            key=lambda pair: (pair[0].unit, -abs(pair[0].value)),
        )
        for _, pairs in groupby(ranked, key=lambda pair: pair[0].unit):
            for rank, (change, _) in enumerate(pairs, 1):
                change.rank = rank
        ordered = ranked + [pair for pair in comparisons if pair[0] is None]
        facts = [
            fact for change, levels in ordered[:request.limit]
            for fact in ([change] + levels if change is not None else levels)
        ]
        if gaps:
            limitations.append("Разность рассчитана только для групп и показателей с полными данными за оба периода.")
        if len(ordered) > request.limit:
            limitations.append(f"Возвращено {request.limit} из {len(ordered)} сравнений; ранжирование выполнено внутри единиц.")
        if len(gaps) > 2 * request.limit:
            limitations.append(f"Показаны {2 * request.limit} из {len(gaps)} пробелов по периодам.")
        return CalculationResult(
            calculation=calculation, facts=facts, gaps=gaps[:2 * request.limit],
            sample=_records(frame.head(request.sample_size)), limitations=limitations,
        )

    def plot(self, request: PlotRequest, output_dir: Path, child_id: str) -> PlotResult:
        keys = list(dict.fromkeys([request.x] + ([request.series] if request.series else [])))
        metrics = list(dict.fromkeys(request.metrics))
        frame, coverage = self._select(request.selection, keys, metrics)
        limitations = _limitations(coverage, metrics)
        outcome = PlotResult(coverage=coverage, limitations=limitations)
        if frame.empty or set(metrics).difference(frame):
            return outcome
        units = {_unit(metric, request.units, request.statistic) for metric in metrics}
        if len(units) != 1:
            outcome.limitations.append("У показателей разные единицы; выберите одну единицу на график.")
            return outcome
        unit = next(iter(units))
        if request.x == "year":
            frame = frame.assign(year=_year_column(frame))
        elif pd.api.types.is_numeric_dtype(frame[request.x]):
            frame = frame.assign(**{request.x: _numeric(frame[request.x])})
        if frame[request.x].isna().any():
            outcome.limitations.append("Строки без пригодного значения на оси X пропущены.")
        frame = frame.dropna(subset=[request.x])
        if request.kind == "line" and not pd.api.types.is_numeric_dtype(frame[request.x]):
            outcome.limitations.append("Для оси X линейного графика нужен числовой столбец.")
            return outcome

        series = []
        for group, rows in _groups(frame, [request.series] if request.series else []):
            for metric in metrics:
                label = request.metric_labels.get(metric, metric)
                if metric == "renewables_share_elec" and label.casefold().strip(" ,()%") == "вэс":
                    label = "ВИЭ"
                values = _numeric(rows[metric]).groupby(rows[request.x]).agg(
                    lambda values: _statistic(values, request.statistic)
                ).dropna()
                if not values.empty:
                    series.append((group, label, values))
        if (
            (request.kind == "line" and all(len(values) < 2 for _, _, values in series))
            or sum(len(values) for _, _, values in series) < 2
        ):
            outcome.limitations.append("Недостаточно наблюдений для выбранного типа графика.")
            return outcome

        figure = Figure(figsize=(9, 5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        categories = frame[request.x].drop_duplicates().sort_values().tolist()
        if request.x == "year" and request.kind == "line":
            bounds = request.selection.year_range
            requested = request.selection.filters.get("year")
            if requested is not None:
                categories = sorted(set(categories) | {year for year in requested if isinstance(year, int)})
            elif bounds:
                categories = list(_period_years(bounds))
            else:
                categories = list(range(int(categories[0]), int(categories[-1]) + 1))
            axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        for index, (group, label, values) in enumerate(series):
            if request.series:
                key = group[request.series]
                group_label = str(key) if key is not None else "(пропуск)"
                label = group_label if len(metrics) == 1 else f"{group_label} · {label}"
            heights = values.reindex(categories).to_numpy(dtype=float, na_value=math.nan)
            if request.kind == "line":
                style = ("-", "--", "-.", ":")[(index // 10) % 4]
                axes.plot(categories, heights, marker="o", linestyle=style, label=label)
            else:
                width = 0.8 / len(series)
                positions = [i + width * (index - (len(series) - 1) / 2) for i in range(len(categories))]
                axes.bar(positions, heights, width=width, label=label)
        if request.kind == "grouped_bar":
            labels = [f"{value:g}" if request.x == "year" else str(value) for value in categories]
            axes.set_xticks(range(len(categories)), labels, rotation=30 if len(categories) > 6 else 0)
        axes.set(title=fill(request.title, width=72), xlabel=request.x_label, ylabel=f"{request.y_label} ({unit})")
        axes.grid(axis="y", alpha=0.25)
        if len(series) > 1 or request.series:
            axes.legend(title=request.legend_title, loc="center left", bbox_to_anchor=(1, 0.5))

        chart_id = uuid4().hex
        relative_path = Path(child_id) / f"{chart_id}.png"
        path = output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
        outcome.chart = Chart(
            id=chart_id, path=relative_path.as_posix(), kind=request.kind, title=request.title,
            caption=request.caption, unit=unit, calculation=Calculation(
                coverage=coverage, group_by=keys, metrics=metrics, statistic=request.statistic,
            ),
        )
        return outcome


def _numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([math.inf, -math.inf], math.nan)


def _statistic(values: pd.Series, statistic: str) -> float | None:
    if statistic == "count":
        return float(values.count())
    valid = values.dropna()
    if valid.empty:
        return None
    value = float(valid.agg(statistic))
    return value if math.isfinite(value) else None


def _groups(frame: pd.DataFrame, keys: list[str]):
    if frame.empty:
        return
    if not keys:
        yield {}, frame
        return
    for _, rows in frame.groupby(keys, dropna=False):
        group = _records(rows[keys].head(1))[0]
        yield group, rows


def _fact(
    request: AggregateRequest, metric: str, group: dict, value: float, years: list[int],
    *, compared_to_years: list[int] | None = None, unit: str | None = None,
) -> NumericFact:
    return NumericFact(
        id=uuid4().hex, metric=metric, statistic=request.statistic, group=group, value=value,
        unit=unit or _unit(metric, request.units, request.statistic), years=years,
        compared_to_years=compared_to_years or [],
    )


def _limitations(coverage: Coverage, metrics: list[str]) -> list[str]:
    limitations = []
    if coverage.missing_columns:
        limitations.append("Нет столбцов: " + ", ".join(coverage.missing_columns) + ".")
    if not coverage.row_count:
        limitations.append("В переданном CSV нет строк для выбранных условий.")
    if coverage.unavailable_values or coverage.missing_years:
        limitations.append("Выборка покрывает лишь часть запрошенных значений или лет.")
    if any(coverage.missing_values.values()):
        limitations.append("В выбранных рядах есть пропуски или значения, недоступные для расчёта.")
    if any(metric.endswith("_share_elec") for metric in metrics):
        limitations.append("Доли приведены в процентах от всей генерации; набор выбранных источников может покрывать её частично.")
    return limitations


def assemble_analysis(
    source: str, results: list[ToolResult], narrative: AnalysisNarrative | None = None,
) -> AnalystReport:
    calculations = []
    facts = []
    charts = []
    limitations = list(narrative.limitations) if narrative else []
    for item in results:
        value = item.value
        if isinstance(value, CalculationResult):
            calculations.append(value.calculation)
            facts.extend(value.facts)
            limitations.extend(value.limitations)
        elif isinstance(value, PlotResult):
            if value.chart:
                charts.append(value.chart)
            limitations.extend(value.limitations)
    return AnalystReport(
        source=source, narrative=narrative, calculations=calculations, facts=facts,
        charts=charts, limitations=list(dict.fromkeys(limitations)),
    )
