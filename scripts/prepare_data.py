"""Подготовка выборки по странам и годам из исторического набора данных OWID Energy."""

import argparse
import csv
import json
from datetime import date, datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import TextIO
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

CSV_URL = "https://owid-public.owid.io/data/energy/owid-energy-data.csv"
CODEBOOK_URL = "https://github.com/owid/energy-data/blob/master/owid-energy-codebook.csv"
ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    "country": {"description": "Название страны"},
    "iso_code": {"description": "Трехбуквенный код страны ISO 3166-1"},
    "year": {"description": "Год наблюдения"},
    "electricity_generation": {"description": "Общая выработка электроэнергии", "unit": "ТВт·ч"},
    "coal_share_elec": {"description": "Доля выработки из угля", "unit": "%"},
    "gas_share_elec": {"description": "Доля выработки из газа", "unit": "%"},
    "nuclear_share_elec": {"description": "Доля атомной генерации", "unit": "%"},
    "renewables_share_elec": {"description": "Доля генерации из возобновляемых источников", "unit": "%"},
}
METRICS = [field for field, details in FIELDS.items() if "unit" in details]
KEYS = ["iso_code", "year"]


def select_rows(source: TextIO, codes: list[str], start: int, end: int) -> pd.DataFrame:
    header = next(csv.reader(source), [])
    source.seek(0)
    missing_columns = sorted(set(FIELDS).difference(header))
    if missing_columns:
        raise ValueError(f"Missing columns: {', '.join(missing_columns)}")
    if len(set(header)) != len(header):
        raise ValueError("CSV header contains duplicate names")

    frame = pd.read_csv(source, usecols=list(FIELDS), dtype={"year": "Int64"})
    chosen = frame.loc[
        frame["iso_code"].isin(codes) & frame["year"].between(start, end),
        list(FIELDS),
    ].copy()
    duplicates = chosen.loc[chosen.duplicated(KEYS, keep=False), KEYS]
    if not duplicates.empty:
        raise ValueError(f"Duplicate country-year pairs: {duplicates.drop_duplicates().values.tolist()}")
    expected = pd.MultiIndex.from_product([codes, range(start, end + 1)], names=KEYS)
    missing_pairs = expected.difference(pd.MultiIndex.from_frame(chosen[KEYS]))
    if len(missing_pairs):
        raise ValueError(f"Missing country-year pairs ({len(missing_pairs)}): {missing_pairs.tolist()}")
    if chosen["country"].isna().any():
        raise ValueError("Selected rows contain missing country names")
    chosen[METRICS] = chosen[METRICS].apply(pd.to_numeric, errors="raise")
    return chosen.sort_values(KEYS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, help="Previously downloaded official OWID CSV.")
    parser.add_argument("--download-date", type=date.fromisoformat, help="Known local input download date (YYYY-MM-DD).")
    parser.add_argument("--countries", nargs="+", default=["DEU", "FRA", "POL"])
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--end-year", type=int, default=2023)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    codes = list(dict.fromkeys(code.upper() for code in args.countries))
    if any(len(code) != 3 or not code.isascii() or not code.isalpha() for code in codes):
        parser.error("--countries requires three-letter ISO codes")
    if not 1 <= args.start_year <= args.end_year <= 9999:
        parser.error("Expected 1 <= start year <= end year <= 9999")
    if args.download_date and not args.input_csv:
        parser.error("--download-date requires --input-csv")

    downloaded = args.download_date
    selection = (codes, args.start_year, args.end_year)
    try:
        if args.input_csv:
            with args.input_csv.open(encoding="utf-8-sig", newline="") as source:
                frame = select_rows(source, *selection)
        else:
            request = Request(
                CSV_URL,
                headers={"User-Agent": "llm-analytics-subagents/1.0", "Accept": "text/csv, */*;q=0.1"},
            )
            with urlopen(request, timeout=45) as response:
                content = response.read().decode("utf-8-sig")
            downloaded = datetime.now(ZoneInfo("Europe/Berlin")).date()
            with StringIO(content) as source:
                frame = select_rows(source, *selection)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")

    period = f"{args.start_year}_{args.end_year}"
    filename = f"energy_{'_'.join(codes).lower()}_{period}.csv"
    csv_bytes = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    missing_counts = frame[METRICS].isna().sum().to_dict()
    manifest = {
        "dataset": "Our World in Data — Energy (legacy)",
        "status": "prepared",
        "csv_url": CSV_URL,
        "codebook_url": CODEBOOK_URL,
        "input_mode": "local_csv" if args.input_csv else "download",
        "download_date": downloaded.isoformat() if downloaded else None,
        "download_date_status": "known" if downloaded else "unknown",
        "output_csv": filename,
        "csv_sha256": sha256(csv_bytes).hexdigest(),
        "period": {"start_year": args.start_year, "end_year": args.end_year, "inclusive": True},
        "filter": {"iso_codes": codes},
        "fields": FIELDS,
        "checks": {
            "required_columns_present": True,
            "unique_country_year_pairs": True,
            "expected_pairs": len(codes) * (args.end_year - args.start_year + 1),
            "actual_pairs": len(frame),
            "missing_values": missing_counts,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / filename).write_bytes(csv_bytes)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.output_dir / filename}")
    print(json.dumps(manifest["checks"], indent=2))
    print(f"Source download date: {manifest['download_date'] or 'unknown'}")


if __name__ == "__main__":
    main()
