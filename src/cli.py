"""Генерация аналитического HTML-отчета по CSV."""

import argparse
import sys
from pathlib import Path

from .agent import Coordinator


def _print_progress(entry: dict) -> None:
    match entry["event"]:
        case "run_started":
            print(f"Журнал {entry['journal_path']}", file=sys.stderr, flush=True)
            return
        case "child_started":
            message = "поручение получено"
        case "model_started":
            message = "запрос к модели"
        case "model_call":
            message = f"вызов модели — {entry['status']}"
        case "model_error":
            message = f"ошибка модели — {entry['error']}"
            if issues := entry.get("validation_issues"):
                message += f" ({issues[0]['type']})"
        case "tool_started":
            message = f"вызов {entry['tool']}"
        case "tool":
            message = f"{entry['tool']} — {entry['status']}"
            if "error" in entry:
                message += f" ({entry['error']})"
            if "http_status" in entry:
                message += f" HTTP {entry['http_status']}"
        case "child_finished" | "run_finished":
            message = f"завершение — {entry['status']} ({entry['reason']})"
        case _:
            return

    label = f"[{entry['timestamp'][11:19]} UTC] {entry['role']}"
    if "step" in entry:
        label += f" · шаг {entry['step']}"
    if "duration_ms" in entry:
        message += f" · {entry['duration_ms'] / 1000:.2f} с"
    print(f"{label} · {message}", file=sys.stderr, flush=True)


def main(*, legacy: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    if legacy:
        parser.add_argument("csv", type=Path)
        parser.add_argument("query")
    else:
        parser.add_argument("--csv", type=Path, required=True, help="Входной CSV.")
        parser.add_argument("--query", required=True, help="Аналитическая цель.")
    parser.add_argument("--output", type=Path, help="Путь итогового HTML.")
    parser.add_argument("--output-dir", type=Path, help="Каталог журнала, JSON и рабочих PNG.")
    args = parser.parse_args()
    try:
        result = Coordinator(on_event=_print_progress).run(
            args.csv, args.query, args.output_dir, output=args.output,
        )
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{result.status} ({result.reason})")
    print(result.html_path)
    print(Path(result.artifacts_dir) / "result.json")
    print(Path(result.artifacts_dir) / "delegation.jsonl")
    for gap in result.gaps:
        print(f"- {gap}")


if __name__ == "__main__":
    main()
