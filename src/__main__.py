import argparse
from pathlib import Path
from uuid import uuid4

from .agent import Coordinator
from .config import ROOT, Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("request")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or ROOT / "report" / "runs" / uuid4().hex
    try:
        result = Coordinator(Settings.from_env()).run(args.csv, args.request, output_dir)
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
