import argparse
import sys
from pathlib import Path
from uuid import uuid4

from .agent import Coordinator
from .config import ROOT, Settings


def _print_progress(entry: dict) -> None:
    match entry["event"]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("request")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or ROOT / "report" / "runs" / uuid4().hex
    try:
        settings = Settings.from_env()
        print(f"Журнал {output_dir / 'delegation.jsonl'}", file=sys.stderr, flush=True)
        result = Coordinator(settings, on_event=_print_progress).run(args.csv, args.request, output_dir)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except ValueError as error:
        parser.error(str(error))
    for child in result.children:
        print(f"{child.assignment.assignee}: {child.status} ({child.reason})")
    print(f"{result.status} ({result.reason})")
    print(output_dir / "result.json")
    print(output_dir / "delegation.jsonl")
    if result.status in {"limit", "error"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
