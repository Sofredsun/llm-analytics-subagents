"""Проверка доказательств и сборка автономного отчета."""

import base64
import json
import re
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from pydantic import HttpUrl, ValidationError

from .schema import (
    Chart, ChildResult, CsvInspection, FinalizeReport, NumericFact, PageResult, ResearchSource, SearchResult,
)


class UnknownReportReference(ValueError):
    pass


class UnverifiedReportNumber(ValueError):
    pass


def _url(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        url = HttpUrl(value)
    except ValidationError:
        return None
    return str(url) if url.username is None and url.password is None else None


def csv_manifest(path: Path) -> dict:
    """Использовать манифест типа «sidecar» только в том случае, если он идентифицирует входной файл."""
    try:
        metadata = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8-sig"))
        if not isinstance(metadata, dict) or metadata.get("output_csv") != path.name:
            return {}
        if "csv_sha256" in metadata:
            digest = sha256()
            with path.open(encoding="utf-8-sig") as source:
                for block in iter(lambda: source.read(65536), ""):
                    digest.update(block.encode("utf-8"))
            if digest.hexdigest() != metadata["csv_sha256"]:
                return {}
        return metadata
    except (OSError, ValueError):
        return {}


def _embedded_png(chart: Chart, directory: Path) -> str:
    path = (directory / chart.path).resolve(strict=True)
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("PNG outside run directory")
    content = path.read_bytes()
    with Image.open(BytesIO(content), formats=["PNG"]) as image:
        image.verify()
    return "data:image/png;base64," + base64.b64encode(content).decode("ascii")


def _source_key(source: ResearchSource) -> str:
    return urlsplit(str(source.url))._replace(fragment="").geturl()


@dataclass
class Evidence:
    facts: dict[str, NumericFact] = field(default_factory=dict)
    findings: dict[str, str] = field(default_factory=dict)
    linked_findings: set[str] = field(default_factory=set)
    charts: dict[str, Chart] = field(default_factory=dict)
    pages: dict[str, ResearchSource] = field(default_factory=dict)
    sources: dict[str, ResearchSource] = field(default_factory=dict)
    confirmed_sources: set[str] = field(default_factory=set)

    def add(self, child: ChildResult) -> None:
        self.linked_findings.update(self.findings.keys() & set(child.assignment.analysis_fact_ids))
        if child.analysis:
            self.facts.update((fact.id, fact) for fact in child.analysis.facts)
            self.charts.update((chart.id, chart) for chart in child.analysis.charts)
            if child.analysis.narrative:
                self.findings.update(
                    (ref, finding.text) for finding in child.analysis.narrative.findings for ref in finding.fact_ids
                )
        for item in child.results:
            if isinstance(item.value, PageResult):
                page = item.value
                self.pages[item.id] = ResearchSource(
                    page_id=item.id, url=page.url, title=page.title, published_on=page.published_on,
                )
        if child.research:
            self.sources.update((source.page_id, source) for source in child.research.sources)
            self.confirmed_sources.update(ref for finding in child.research.findings for ref in finding.page_ids)

    def validate(self, report: FinalizeReport) -> FinalizeReport:
        numeric = [*report.analysis, *report.discussion, *report.hypotheses, *report.conclusions]
        cited = [*report.external, *report.discussion, *report.hypotheses]
        facts = {*report.summary_fact_ids, *(ref for item in numeric for ref in item.fact_ids)}
        sources = {ref for item in cited for ref in item.source_ids}
        external = {ref for item in report.external for ref in item.source_ids}
        if facts.difference(self.facts) or sources.difference(self.sources) or external.difference(self.confirmed_sources):
            raise UnknownReportReference
        prose = [
            report.title or "", report.summary, *report.limitations, *report.further_work,
            *(item.text for item in [*report.analysis, *report.conclusions, *cited]),
        ]
        if any(re.search(r"\d|https?://", line, re.IGNORECASE) for line in prose):
            raise UnverifiedReportNumber
        return report

    def coverage(self, children: list[ChildResult], *, chart_ids: set[str] | None = None) -> list[str]:
        gaps = []
        if not self.findings:
            gaps.append("Аналитик не вернул интерпретацию с проверенными числовыми фактами.")
        kinds = {chart.kind for key, chart in self.charts.items() if chart_ids is None or key in chart_ids}
        if len(kinds) < 2:
            gaps.append("Для полного анализа нужны два доступных графика разных типов.")
        web_refs = {ref for child in children for ref in child.assignment.analysis_fact_ids}
        if not web_refs:
            gaps.append("Нет веб-поручения с явной ссылкой на ID вычисленного факта аналитика.")
        elif not self.linked_findings:
            gaps.append("Переданные исследователю расчёты не связаны с интерпретацией аналитика.")
        if not any(isinstance(item.value, SearchResult) and item.value.hits for child in children for item in child.results):
            gaps.append("Веб-поиск не вернул источники.")
        if not any(child.research and child.research.findings for child in children):
            gaps.append("Подтвержденные внешние сведения отсутствуют.")
        if len({_source_key(self.sources[ref]) for ref in self.confirmed_sources}) < 3:
            gaps.append("Исследователь обосновал выводы менее чем тремя различными веб-страницами.")
        return gaps

    def report_gaps(self, report: FinalizeReport | None) -> list[str]:
        if report is None:
            return ["Основной агент не завершил структурированное содержание отчета."]
        gaps = []
        required = {
            "заголовок": report.title,
            "числовые факты в резюме": report.summary_fact_ids,
            "анализ данных": report.analysis,
            "обзор внешних сведений": report.external,
            "обсуждение связи с данными": report.discussion,
            "выводы": report.conclusions,
            "ограничения": report.limitations,
            "направления дальнейшей работы": report.further_work,
        }
        missing = [label for label, value in required.items() if not value]
        if missing:
            gaps.append("В содержании отчета отсутствуют следующие элементы — " + ", ".join(missing) + ".")
        if len({_source_key(self.sources[ref]) for item in report.external for ref in item.source_ids}) < 3:
            gaps.append("В обзоре внешних сведений использовано менее трех различных источников.")
        return gaps

    def images(self, directory: Path) -> tuple[dict[str, str], list[str]]:
        images, gaps = {}, []
        for chart in self.charts.values():
            try:
                images[chart.id] = _embedded_png(chart, directory)
            except (OSError, ValueError, SyntaxError):
                gaps.append(f"Не удалось встроить PNG «{chart.title}».")
        return images, gaps


def _list(items) -> str:
    rows = "".join(f"<li>{item}</li>" for item in items)
    return f"<ul>{rows}</ul>" if rows else "<p>Сведения недоступны.</p>"


def _section(title: str, body: str) -> str:
    return f"<section><h2>{title}</h2>{body}</section>"


def _years(years) -> str:
    if not years:
        return "неизвестен"
    ordered = sorted(set(years))
    ranges = []
    start = end = ordered[0]
    for year in ordered[1:]:
        if year == end + 1:
            end = year
        else:
            ranges.append(str(start) if start == end else f"{start}–{end}")
            start = end = year
    ranges.append(str(start) if start == end else f"{start}–{end}")
    return ", ".join(ranges)


def _fact_label(fact: NumericFact) -> str:
    statistic = {
        "mean": "среднее", "sum": "сумма", "median": "медиана",
        "min": "минимум", "max": "максимум", "count": "число наблюдений",
    }[fact.statistic]
    group = ", ".join(f"{key}={value}" for key, value in fact.group.items())
    period = _years(fact.years)
    if fact.compared_to_years:
        period = f"{_years(fact.compared_to_years)} → {period}"
        statistic = "изменение, " + statistic
    label = ", ".join(filter(None, (fact.metric, group, period, statistic)))
    return f"{label} = {fact.value:.10g} {fact.unit}"


def _link(url: str, title: str) -> str:
    return f'<a href="{escape(url)}">{escape(title)}</a>'


def _metadata(inspection: CsvInspection, metadata: dict, evidence: Evidence) -> str:
    dataset = metadata.get("dataset")
    dataset = dataset if isinstance(dataset, str) and dataset.strip() else "неизвестен"
    downloaded = metadata.get("download_date")
    try:
        downloaded = date.fromisoformat(downloaded).isoformat()
    except (TypeError, ValueError):
        downloaded = "неизвестна"
    fields = metadata.get("fields")
    fields = fields if isinstance(fields, dict) else {}
    observed_units = {}
    for item in [*evidence.facts.values(), *evidence.charts.values()]:
        if item.unit != "ед. CSV":
            metrics = [item.metric] if isinstance(item, NumericFact) else item.calculation.metrics
            for metric in metrics:
                observed_units.setdefault(metric, set()).add(item.unit)
    units = []
    for col in inspection.columns:
        info = fields.get(col.name)
        unit = info.get("unit") if isinstance(info, dict) else None
        description = info.get("description") if isinstance(info, dict) else None
        if not isinstance(unit, str) or not unit.strip():
            inferred = sorted(observed_units.get(col.name, ()))
            if inferred:
                unit = ", ".join(inferred) + " (в расчётах)"
            elif col.unit:
                unit = col.unit + " (по имени столбца)"
            else:
                unit = "неизвестна или неприменима"
        label = f"<code>{escape(col.name)}</code>"
        if isinstance(description, str) and description.strip():
            label += " · " + escape(description)
        units.append(f"{label} · {escape(col.dtype)} · {escape(unit)} · пропусков {col.missing}")
    years = {year for fact in evidence.facts.values() for year in [*fact.years, *fact.compared_to_years]}
    years.update(year for chart in evidence.charts.values() for year in chart.calculation.coverage.years)
    origin = _url(metadata.get("csv_url"))
    return (
        f"<p>Файл <code>{escape(inspection.source)}</code> · {inspection.row_count} строк.</p>"
        f"<p>Набор данных — {escape(dataset)}. Источник CSV — "
        f"{_link(origin, origin) if origin else 'неизвестен'}. Дата загрузки — {escape(downloaded)}.</p>"
        f"<p>Период CSV — {_years(inspection.years)}. Период анализа — {_years(years)}.</p>"
        "<h3>Столбцы, типы и единицы</h3>" + _list(units)
    )


def render_report(
    request: str, inspection: CsvInspection, metadata: dict, evidence: Evidence,
    children: list[ChildResult], report: FinalizeReport | None, gaps: list[str], images: dict[str, str],
) -> str:
    title = escape(report.title if report and report.title else "Аналитический отчёт")
    status = "Частичный отчёт" if gaps else "Полный отчёт"
    source_labels = {ref: f"Веб-источник {number}" for number, ref in enumerate(evidence.pages, 1)}

    def statement(text, fact_ids=(), source_ids=()):
        refs = [
            *(_link(f"#fact-{ref}", _fact_label(evidence.facts[ref])) for ref in dict.fromkeys(fact_ids)),
            *(_link(f"#source-{ref}", source_labels[ref]) for ref in dict.fromkeys(source_ids)),
        ]
        return escape(text) + (f' <span class="refs">{" · ".join(refs)}</span>' if refs else "")

    summary = statement(report.summary, report.summary_fact_ids) if report else "Сохранены доступные результаты прогона."
    analysis = [statement(item.text, item.fact_ids) for item in report.analysis] if report else []
    if not analysis:
        analysis = list(dict.fromkeys(
            statement("Результат вычислений.", item.fact_ids)
            for child in children if child.analysis and child.analysis.narrative
            for item in child.analysis.narrative.findings
        ))
        if not analysis and evidence.facts:
            analysis = ["Вычисленные показатели приведены в таблице ниже."]
    facts = "".join(
        f'<li id="fact-{escape(fact.id)}">{escape(_fact_label(fact))}</li>' for fact in evidence.facts.values()
    )
    figures = "".join(
        f'<figure><img src="{images[chart.id]}" alt="{escape(chart.title)}">'
        f"<figcaption>{escape(chart.caption)} · {escape(chart.unit)}</figcaption></figure>"
        for chart in evidence.charts.values() if chart.id in images
    )
    external = [statement(item.text, source_ids=item.source_ids) for item in report.external] if report else []
    discussion = [statement(item.text, item.fact_ids, item.source_ids) for item in report.discussion] if report else []
    hypotheses = [statement(item.text, item.fact_ids, item.source_ids) for item in report.hypotheses] if report else []
    if not external:
        external = list(dict.fromkeys(
            statement(item.text, source_ids=item.page_ids)
            for child in children if child.research for item in child.research.findings
        ))
    if not hypotheses:
        hypotheses = list(dict.fromkeys(
            statement(item.text, source_ids=item.page_ids)
            for child in children if child.research for item in child.research.hypotheses
        ))
    conclusions = [statement(item.text, item.fact_ids) for item in report.conclusions] if report else []
    limitations = [*(report.limitations if report else []), *gaps]
    further_work = report.further_work if report else []
    for child in children:
        if child.analysis:
            limitations.extend(child.analysis.limitations)
            if child.analysis.narrative and not (report and report.further_work):
                further_work = [*further_work, *child.analysis.narrative.research_questions]
        if child.research and child.status == "ok":
            limitations.extend(child.research.gaps)
    sources = [f"<li>Входной CSV · <code>{escape(inspection.source)}</code></li>"]
    for label, key in (("Исходный CSV", "csv_url"), ("Описание полей", "codebook_url")):
        if url := _url(metadata.get(key)):
            sources.append(f"<li>{_link(url, label)}</li>")
    for ref, page in evidence.pages.items():
        label = f"{source_labels[ref]} · {page.title}"
        published = page.published_on.isoformat() if page.published_on else "дата публикации неизвестна"
        use = "" if ref in evidence.sources else " · прочитана, вывод не подтверждён"
        sources.append(
            f'<li id="source-{escape(ref)}">{_link(str(page.url), label)} · {published}{use}</li>'
        )
    sections = [
        _section("Цель", f"<p>{escape(request)}</p>"),
        _section("Данные, период и единицы", _metadata(inspection, metadata, evidence)),
        _section("Краткое резюме", f"<p>{summary}</p>"),
        _section("Анализ данных", _list(analysis) + figures
                 + (f"<details><summary>Проверенные числовые факты</summary><ul>{facts}</ul></details>" if facts else "")),
        _section("Подтверждённые внешние сведения", _list(external)),
        _section("Связь с данными", _list(discussion) + "<h3>Гипотезы о причинах</h3>" + _list(hypotheses)),
        _section("Выводы", _list(conclusions)),
        _section("Ограничения", _list(escape(item) for item in dict.fromkeys(limitations))),
        _section("Дальнейшая работа", _list(escape(item) for item in dict.fromkeys(further_work))),
        _section("Источники", f"<ul>{''.join(sources)}</ul>"),
    ]
    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ max-width: 58rem; margin: 3rem auto; padding: 0 1.2rem; color: #192733;
       background: #fff; font: 1rem/1.65 system-ui, sans-serif; overflow-wrap: anywhere; }}
h1, h2, h3 {{ line-height: 1.2; }}
section {{ border-top: 1px solid #cdd6dd; padding: 1rem 0; }}
a {{ color: #135080; }} li {{ margin-bottom: .35rem; }}
figure {{ margin: 1.5rem 0; }} img {{ display: block; max-width: 100%; height: auto; }}
figcaption, .refs {{ color: #415565; }} code {{ font-size: .94em; }}
</style>
</head>
<body>
<header><p>{status}</p><h1>{title}</h1></header>
<main>{''.join(sections)}</main>
</body>
</html>
"""
