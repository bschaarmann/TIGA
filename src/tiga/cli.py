from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean

from dotenv import load_dotenv

from tiga.config import load_config, resolve_config_path
from tiga.data.prepare import DatasetSummary, prepare_data, validate_prepared_data
from tiga.experiments import run_experiments
from tiga.runner import AgentCaseExecutor


_SUMMARY_METRICS = (
    ("eval_f1_edge", "Edge F1"),
    ("eval_f1_ancestor", "Ancestor F1"),
    ("eval_f1_entity", "Entity F1"),
)


def _load_config_environment(config_path: Path) -> None:
    config_directory = config_path.expanduser().resolve().parent
    dotenv_paths = [config_directory / ".env"]
    project_root = next(
        (
            parent
            for parent in config_directory.parents
            if (parent / "pyproject.toml").is_file()
        ),
        None,
    )
    if project_root is not None:
        dotenv_paths.append(project_root / ".env")

    for dotenv_path in dotenv_paths:
        if dotenv_path.is_file():
            load_dotenv(dotenv_path=dotenv_path, override=False)
            return


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiga",
        description="Reproducible taxonomy-induction experiments",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("prepare-data", "download, transform, and validate benchmark data"),
        ("validate-data", "validate prepared benchmark data"),
    ):
        command_parser = subparsers.add_parser(command, help=help_text)
        command_parser.add_argument(
            "--config",
            type=Path,
            default=Path("configs/reproduction.toml"),
            help="experiment TOML file",
        )
    run_parser = subparsers.add_parser("run", help="run the experiment matrix")
    run_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/reproduction.toml"),
        help="experiment TOML file",
    )
    run_parser.add_argument(
        "--run-id",
        help="optional path-safe output run identifier",
    )
    return parser


def _print_summaries(summaries: Sequence[DatasetSummary]) -> None:
    for summary in summaries:
        print(
            f"{summary.name}: {summary.record_count} records "
            f"sha256={summary.sha256} path={summary.path}"
        )


def _format_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]

    def format_row(row: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(row, widths))

    return "\n".join(
        [
            format_row(headers),
            format_row(tuple("-" * width for width in widths)),
            *(format_row(row) for row in rows),
        ]
    )


def _average_row(
    label: tuple[str, ...],
    rows: list[dict[str, str]],
) -> tuple[str, ...]:
    successful = [row for row in rows if row["status"] == "success"]
    averages = []
    for column, _ in _SUMMARY_METRICS:
        values = [float(row[column]) for row in successful if row[column]]
        averages.append(f"{fmean(values):.4f}" if values else "n/a")
    return (*label, f"{len(successful)}/{len(rows)}", *averages)


def _mean_column(rows: list[dict[str, str]], column: str) -> str:
    values = [float(row[column]) for row in rows if row.get(column)]
    return f"{fmean(values):.2f}" if values else "n/a"


def _print_strategy_summary(results: list[dict[str, str]]) -> None:
    strategies = {result.get("strategy") or "llm_agent" for result in results}
    if strategies == {"llm_agent"}:
        return
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for result in results:
        strategy = result.get("strategy") or "llm_agent"
        if result.get("hybrid_variant"):
            strategy = f"{strategy}:{result['hybrid_variant']}"
        key = (
            strategy,
            result.get("decision_model") or result.get("model_config") or "",
            result["taxo_name"],
        )
        groups[key].append(result)
    metric_headers = tuple(label for _, label in _SUMMARY_METRICS)
    print("\nBy strategy and dataset, across all repetitions")
    print(
        _format_table(
            (
                "Strategy",
                "Model",
                "Dataset",
                "Success",
                *metric_headers,
                "Time (s)",
                "Escal.",
                "LLM calls",
            ),
            [
                (
                    *_average_row(key, rows),
                    _mean_column(rows, "inference_time_s"),
                    _mean_column(rows, "escalations"),
                    _mean_column(rows, "llm_calls"),
                )
                for key, rows in groups.items()
            ],
        )
    )


def _print_run_result_summary(results_path: Path) -> None:
    with results_path.open(encoding="utf-8", newline="") as results_file:
        results = list(csv.DictReader(results_file))
    if not results:
        return

    by_dataset: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_repetition: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for result in results:
        dataset = result["taxo_name"]
        repetition = result["replicated_Id"]
        by_dataset[dataset].append(result)
        by_repetition[(dataset, repetition)].append(result)

    metric_headers = tuple(label for _, label in _SUMMARY_METRICS)
    print("\nResult averages (successful cases only)")
    print("\nBy dataset, across all repetitions")
    print(
        _format_table(
            ("Dataset", "Success", *metric_headers),
            [
                _average_row((dataset,), dataset_rows)
                for dataset, dataset_rows in by_dataset.items()
            ],
        )
    )
    print("\nBy dataset and repetition")
    print(
        _format_table(
            ("Dataset", "Rep.", "Success", *metric_headers),
            [
                _average_row((dataset, f"{int(repetition):04d}"), repetition_rows)
                for (dataset, repetition), repetition_rows in by_repetition.items()
            ],
        )
    )
    _print_strategy_summary(results)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    _load_config_environment(arguments.config)
    config = load_config(arguments.config)
    data_root = resolve_config_path(arguments.config, config.data.root_dir)

    if arguments.command == "run":
        output_root = resolve_config_path(arguments.config, config.output.root_dir)
        executor = AgentCaseExecutor(config)
        summary = run_experiments(
            config,
            data_root,
            output_root,
            case_executor=executor,
            run_id=arguments.run_id,
        )
        print(
            f"{summary.case_count} cases, {summary.failure_count} failed; "
            f"results={summary.results_path}"
        )
        _print_run_result_summary(summary.results_path)
        return 1 if summary.failure_count else 0
    if arguments.command == "prepare-data":
        summaries = prepare_data(config.data, data_root)
    else:
        summaries = validate_prepared_data(config.data, data_root)
    _print_summaries(summaries)
    return 0