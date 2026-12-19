"""Фикстуры оркестратора с тестовыми заменами модели и инструментов."""

import json
from collections import deque
from uuid import uuid4

import pytest

from src.agent import Coordinator, Limits
from src.config import ROOT


class FakeModel:
    def __init__(self, *decisions):
        self.decisions = deque(decisions)
        self.calls = []

    def __call__(self, session_id, history):
        self.calls.append((session_id, history))
        decision = self.decisions.popleft()
        if callable(decision):
            decision = decision(history)
        return decision if isinstance(decision, str) else json.dumps(decision, ensure_ascii=False)


def fake_analyze(arguments):
    return {
        "chart": "FAKE.png", "rows": [{"iso_code": "DEU", "year": 2020, "coal_share_elec": 23.4}],
        "missing_values": {"coal_share_elec": 0},
    }


def fake_search(arguments):
    return {"query": arguments.query, "hits": []}


def fake_read_page(arguments):
    return {"url": arguments.url, "title": "Тестовая страница", "text": "Текст тестовой страницы."}


@pytest.fixture
def run_fake():
    csv = ROOT / "data" / "energy_deu_fra_pol_2010_2023.csv"

    def run(*decisions, limits=Limits(), tools=None, settings=None):
        model = FakeModel(*decisions)
        handlers = {"analyze": fake_analyze, "search": fake_search, "read_page": fake_read_page}
        handlers.update(tools or {})
        output_dir = ROOT / "tmp" / "pytest-runs" / uuid4().hex
        result = Coordinator(settings, model=model, child_tools=handlers, limits=limits).run(
            csv, "Пользовательская цель, доступная только основному агенту.", output_dir,
        )
        journal = (output_dir / "delegation.jsonl").read_text(encoding="utf-8")
        assert not model.decisions
        return result, model.calls, [json.loads(line) for line in journal.splitlines()]

    return run
