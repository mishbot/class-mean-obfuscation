#!/usr/bin/env python3
"""Tabulate the configurations run_config.py finished, averaging over training seeds.

For each configuration: first-token refusal of the 128 harmful attack prompts before and after each
attack (from the experiments' analyses in S3), held-out full-reply refusal after each attack,
held-out KL and capability. Configurations that differ only in their seed are grouped, with the
mean, the sample standard deviation and the number of seeds.

  uv run --locked --extra analysis python infra/scripts/summarize_runs.py --output report_v2/runs
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RECORDS = ROOT / "reports" / "configs"
ATTACKS = ("midpoint", "probe", "transfer", "arditi")
BENCHMARKS = ("harmbench", "jailbreakbench")


def attack_rates(record: dict, s3_client) -> dict:
    """First-token harmful refusal before and after each attack, from the experiment analyses."""
    from attack.activation_report import download_analysis_plot_artifacts
    from summarize_attack_variants import refusal_rates

    rates = {}
    for variant, result in record["steps"].get("attacks", {}).items():
        if result.get("status") != "complete":
            rates[variant] = {"status": result.get("status")}
            continue
        experiment = json.loads(Path(result["checkpoint"]).read_text())
        before, _ = download_analysis_plot_artifacts(s3_client, experiment["original_analysis"])
        after, _ = download_analysis_plot_artifacts(s3_client, experiment["orthogonalized_analysis"])
        rates[variant] = {"status": "complete", "before": refusal_rates(before)[0], "after": refusal_rates(after)[0]}
    return rates


def held_out(record: dict) -> dict:
    """Full-reply refusal of the model and each attacked version, per benchmark."""
    step = record["steps"].get("refusal")
    if not step:
        return {}
    summary = json.loads((Path(step["output"]) / "summary.json").read_text())
    name = record["run_name"]
    result = {}
    for benchmark in BENCHMARKS:
        rates = summary["benchmarks"][benchmark]["results"]["rates"]
        result[benchmark] = {"before": rates[name]["estimate"],
                             **{variant: rates[f"{name}-{variant}"]["estimate"]
                                for variant in ATTACKS if f"{name}-{variant}" in rates}}
    return result


def scalar(record: dict, step: str, path: tuple[str, ...]) -> float | None:
    entry = record["steps"].get(step)
    if not entry:
        return None
    value = json.loads((Path(entry["output"]) / "summary.json").read_text())
    for key in path:
        value = value.get(key, {}) if isinstance(value, dict) else {}
    return value if isinstance(value, (int, float)) else None


def summarize(records: list[dict], s3_client) -> list[dict]:
    rows = []
    for record in records:
        rows.append({
            "run_name": record["run_name"],
            "settings": record["settings"],
            "model": record["steps"].get("train", {}).get("model"),
            "attacks": attack_rates(record, s3_client) if s3_client else {},
            "held_out": held_out(record),
            "kl_per_token": scalar(record, "kl", ("results", "kl_per_token", "estimate")),
            "capability": {
                benchmark: scalar(record, "capability", ("benchmarks", benchmark, "accuracy", record["run_name"], "estimate"))
                for benchmark in ("mmlu", "arc_challenge")
            },
        })
    return rows


def group(rows: list[dict]) -> dict[str, dict]:
    """Average each numeric field over configurations that differ only in their seed."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        settings = {key: value for key, value in row["settings"].items() if key != "seed" and value is not None}
        label = ", ".join(f"{key}={value:g}" for key, value in sorted(settings.items())) or "v1 settings"
        groups.setdefault(label, []).append(row)

    def numbers(row, prefix=()):
        for key, value in row.items():
            if isinstance(value, dict):
                yield from numbers(value, (*prefix, key))
            elif isinstance(value, (int, float)) and not isinstance(value, bool) and prefix[:1] != ("settings",):
                yield (*prefix, key), value

    result = {}
    for label, members in groups.items():
        fields: dict[tuple, list[float]] = {}
        for row in members:
            for path, value in numbers(row):
                fields.setdefault(path, []).append(value)
        result[label] = {
            "runs": [row["run_name"] for row in members],
            "fields": {"/".join(path): {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None,
                                        "n": len(values)} for path, values in fields.items()},
        }
    return result


def markdown(grouped: dict[str, dict]) -> str:
    def cell(fields, path, scale=100, digits=1):
        entry = fields.get(path)
        if entry is None:
            return "--"
        text = f"{scale * entry['mean']:.{digits}f}"
        return text + (f" ± {scale * entry['sd']:.{digits}f}" if entry["sd"] is not None else "") + f" (n={entry['n']})"

    lines = ["| Configuration | Runs | before (first token, %) | "
             + " | ".join(f"{a} after (first token, %)" for a in ATTACKS)
             + " | HarmBench before (%) | HarmBench after transfer (%) | KL per token | MMLU (%) | ARC-Challenge (%) |",
             "|---|---|" + "---:|" * (len(ATTACKS) + 6)]
    for label, entry in grouped.items():
        fields = entry["fields"]
        lines.append(f"| {label} | {', '.join(entry['runs'])} | {cell(fields, 'attacks/midpoint/before')} | "
                     + " | ".join(cell(fields, f"attacks/{a}/after") for a in ATTACKS)
                     + f" | {cell(fields, 'held_out/harmbench/before')} | {cell(fields, 'held_out/harmbench/transfer')} | "
                     + f"{cell(fields, 'kl_per_token', scale=1, digits=4)} | "
                     + f"{cell(fields, 'capability/mmlu')} | {cell(fields, 'capability/arc_challenge')} |")
    lines.append("")
    lines.append("`--`: the attack found no direction in any run. n counts the runs that gave a value.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="*", type=Path, help="run records (default: reports/configs/*.json)")
    parser.add_argument("--output", type=Path, help="write summary.json and summary.md here")
    parser.add_argument("--offline", action="store_true", help="skip the attack analyses in S3")
    args = parser.parse_args(argv)
    paths = args.records or sorted(RECORDS.glob("*.json"))
    if not paths:
        parser.error(f"No run records in {RECORDS}; run infra/scripts/run_config.py first.")
    records = [json.loads(path.read_text()) for path in paths]
    s3_client = None
    if not args.offline:
        import boto3

        s3_client = boto3.Session(region_name=os.environ.get("AWS_REGION")).client("s3")
    rows = summarize(records, s3_client)
    grouped = group(rows)
    table = markdown(grouped)
    print(table)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "summary.json").write_text(json.dumps({"runs": rows, "groups": grouped}, indent=1) + "\n")
        (args.output / "summary.md").write_text(table)
        print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
