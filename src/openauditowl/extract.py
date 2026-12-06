"""Standalone extractor available to the agent inside its execution environment."""

import argparse
from pathlib import Path

if __package__:
    from .findings import extract_report, validate_report, write_json
else:
    from findings import extract_report, validate_report, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--audit-name")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_report(args.report)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    write_json(args.out, extract_report(args.report, args.audit_name))


if __name__ == "__main__":
    main()
