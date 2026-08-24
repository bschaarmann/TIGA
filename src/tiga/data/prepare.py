from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tiga.config import BenchmarkName, DataConfig
from tiga.data.google_product import build_google_product_mini
from tiga.data.io import load_records, sha256_file, write_records
from tiga.data.schema import BenchmarkRecord
from tiga.data.semeval import SEMEVAL_TAXONOMY_FILES, build_semeval_records
from tiga.data.sources import (
    SOURCE_MANIFEST,
    SourceArtifact,
    SourceIntegrityError,
    UrlOpener,
    extract_tar_archive,
    fetch_source,
)


@dataclass(frozen=True)
class DatasetSummary:
    name: BenchmarkName
    path: Path
    record_count: int
    sha256: str


def dataset_output_path(data_root: Path | str, name: BenchmarkName) -> Path:
    return Path(data_root) / "processed" / name / "test.json"


def _ensure_semeval_sources(
    archive_path: Path,
    source_dir: Path,
) -> None:
    missing_files = [
        filename
        for filename in SEMEVAL_TAXONOMY_FILES
        if not (source_dir / filename).is_file()
    ]
    if not missing_files:
        return

    if source_dir.parts[-2:] != ("gs_taxo", "EN"):
        raise ValueError(
            "SemEval source_dir must end with 'gs_taxo/EN' when extraction is needed"
        )
    extraction_root = source_dir.parent.parent
    if extraction_root.exists():
        raise SourceIntegrityError(
            f"Incomplete SemEval extraction at {extraction_root}: {missing_files}"
        )

    extract_tar_archive(
        archive_path,
        extraction_root,
        strip_prefix=extraction_root.name,
    )
    missing_files = [
        filename
        for filename in SEMEVAL_TAXONOMY_FILES
        if not (source_dir / filename).is_file()
    ]
    if missing_files:
        raise SourceIntegrityError(
            f"SemEval archive is missing expected taxonomies: {missing_files}"
        )


def _build_dataset_records(
    name: BenchmarkName,
    config: DataConfig,
    data_root: Path,
    downloaded_source: Path,
) -> list[BenchmarkRecord]:
    if name in {"wordnet", "dblp"}:
        return load_records(downloaded_source)
    if name == "google-product-mini":
        source_path = data_root / config.google_product.source_file
        return build_google_product_mini(
            source_path,
            config.google_product.roots,
            expected_version=config.google_product.version,
        )
    if name == "semeval2016-17":
        source_dir = data_root / config.semeval.source_dir
        _ensure_semeval_sources(downloaded_source, source_dir)
        return build_semeval_records(
            source_dir,
            min_entities=config.semeval.min_entities,
            max_entities=config.semeval.max_entities,
            fallback_min_entities=config.semeval.fallback_min_entities,
            disjoint=config.semeval.disjoint,
        )
    raise ValueError(f"Unsupported benchmark: {name}")


def prepare_data(
    config: DataConfig,
    data_root: Path | str,
    *,
    source_manifest: Mapping[str, SourceArtifact] = SOURCE_MANIFEST,
    opener: UrlOpener | None = None,
) -> list[DatasetSummary]:
    root = Path(data_root)
    for name in config.datasets:
        try:
            source = source_manifest[name]
        except KeyError as error:
            raise ValueError(f"No source manifest entry for benchmark: {name}") from error

        fetch_kwargs = {"opener": opener} if opener is not None else {}
        downloaded_source = fetch_source(
            source,
            root,
            timeout_seconds=config.download_timeout_seconds,
            **fetch_kwargs,
        )
        records = _build_dataset_records(name, config, root, downloaded_source)
        if not records:
            raise ValueError(f"Prepared dataset has no records: {name}")
        write_records(dataset_output_path(root, name), records)

    return validate_prepared_data(config, root)


def validate_prepared_data(
    config: DataConfig,
    data_root: Path | str,
) -> list[DatasetSummary]:
    summaries: list[DatasetSummary] = []
    for name in config.datasets:
        path = dataset_output_path(data_root, name)
        records = load_records(path)
        if not records:
            raise ValueError(f"Prepared dataset is empty: {path}")
        summaries.append(
            DatasetSummary(
                name=name,
                path=path,
                record_count=len(records),
                sha256=sha256_file(path),
            )
        )
    return summaries