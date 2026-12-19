"""Воспроизведение сценариев формирования отчётов через src.cli."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

from dotenv import load_dotenv

from src.config import ROOT, required_env

SCENARIOS = {
    "01_full": ("full_report", "srezai"),
    "02_comparison": ("compare_years", "srezai"),
    "03_web_unavailable": ("full_report", "disabled"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--scenario", action="append", choices=SCENARIOS,
        help="Сценарий для повторного запуска. По умолчанию выполняются все три.",
    )
    args = parser.parse_args()
    selected = {name: spec for name, spec in SCENARIOS.items() if not args.scenario or name in args.scenario}
    requests_path = ROOT / "report" / "requests.json"
    csv_path = ROOT / "data" / "energy_deu_fra_pol_2010_2023.csv"
    load_dotenv(ROOT / ".env")
    try:
        for name in ("LITELLM_BASE_URL", "LITELLM_API_KEY", "MODEL_NAME"):
            required_env(name)
        if any(provider == "srezai" for _, provider in selected.values()):
            required_env("SREZAI_API_KEY")
        requests = json.loads(requests_path.read_text(encoding="utf-8"))
        csv_checksum = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    environment = os.environ.copy()

    runs = ROOT / "report" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch = runs / f"lab03-{stamp}-{uuid4().hex[:12]}"
    batch.mkdir()
    settings = {
        "csv": csv_path.relative_to(ROOT).as_posix(),
        "csv_sha256": csv_checksum,
        "requests_file": requests_path.relative_to(ROOT).as_posix(),
        "model": environment["MODEL_NAME"],
        "scenarios": {
            name: {"request_key": key, "request": requests[key], "search_provider": provider}
            for name, (key, provider) in selected.items()
        },
    }
    (batch / "inputs.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Каталог серии — {batch}", flush=True)

    summary = []
    failed = False
    for name, (key, provider) in selected.items():
        directory = batch / name
        print(f"\n{name} · поиск {provider}", flush=True)
        command = [
            sys.executable, "-X", "utf8", "-u", "-m", "src.cli",
            "--csv", str(csv_path), "--query", requests[key], "--output-dir", str(directory),
        ]
        code = subprocess.run(command, cwd=ROOT, env={**environment, "WEB_SEARCH_PROVIDER": provider}).returncode
        if code == 130:
            return 130
        result_path = directory / "result.json"
        if code or not result_path.is_file():
            summary.append(f"{name} · CLI завершился без результата (код {code})")
            failed = True
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        status, reason, run_id = result["status"], result["reason"], result["parent_id"]
        summary.append(f"{name} · {status} ({reason}) · {run_id}")
        if provider == "disabled":
            observed = any("search_disabled" in child["errors"] for child in result["children"])
            failed |= status != "partial" or not observed
        else:
            failed |= status != "ok"

    print("\nИтоги запусков", flush=True)
    print(*summary, sep="\n", flush=True)
    print(f"Артефакты — {batch}", flush=True)
    return int(failed)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
