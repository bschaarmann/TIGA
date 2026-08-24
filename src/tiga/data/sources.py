from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable

from tiga.data.io import sha256_file


class SourceIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class SourceArtifact:
    name: str
    url: str
    sha256: str
    relative_path: Path


SOURCE_MANIFEST = {
    "dblp": SourceArtifact(
        name="dblp",
        url=(
            "https://raw.githubusercontent.com/QingkaiZeng/Chain-of-Layer/"
            "d4ddce923ef72f3fd613de33f1f69458dfd44cfa/"
            "dataset/processed/dblp/test.json"
        ),
        sha256="a1e4289476be4bf88240aa106d848024aa70e32a48ae9480677eae3a84a6f81d",
        relative_path=Path("raw/chain-of-layer/dblp/test.json"),
    ),
    "wordnet": SourceArtifact(
        name="wordnet",
        url=(
            "https://raw.githubusercontent.com/QingkaiZeng/Chain-of-Layer/"
            "d4ddce923ef72f3fd613de33f1f69458dfd44cfa/"
            "dataset/processed/wordnet/test.json"
        ),
        sha256="f8ccbfd505005b7ae7abbfeab1d4a5d62a1c1a9b8f46a3ce8d3df3fdcecb7625",
        relative_path=Path("raw/chain-of-layer/wordnet/test.json"),
    ),
    "semeval2016-17": SourceArtifact(
        name="semeval2016-17",
        url=(
            "https://alt.qcri.org/semeval2016/task13/data/uploads/"
            "texeval-2_testdata_1.2.tar.gz"
        ),
        sha256="c8b9c5759783252b1c4c069e838eaf48d4fe59a761aa591b2555ad95e599e964",
        relative_path=Path("raw/TExEval-2_testdata_1.2.tar.gz"),
    ),
    "google-product-mini": SourceArtifact(
        name="google-product-mini",
        url=(
            "https://web.archive.org/web/20150611104220id_/"
            "http://www.google.com:80/basepages/producttype/"
            "taxonomy-with-ids.en-US.txt"
        ),
        sha256="9f24052ec2f7b97ae0068c403b4c436e21f6c1e06935baeda6ccf13bd41787c6",
        relative_path=Path(
            "raw/google-product-taxonomy/taxonomy-with-ids.en-US.txt"
        ),
    ),
}


UrlOpener = Callable[..., BinaryIO]


def _safe_archive_parts(member_name: str) -> tuple[str, ...]:
    member_path = PurePosixPath(member_name)
    if (
        "\\" in member_name
        or member_path.is_absolute()
        or ".." in member_path.parts
    ):
        raise SourceIntegrityError(f"Archive contains unsafe path: {member_name}")
    return tuple(part for part in member_path.parts if part not in {"", "."})


def extract_tar_archive(
    archive_path: Path | str,
    destination: Path | str,
    *,
    strip_prefix: str | None = None,
) -> Path:
    destination_path = Path(destination)
    if destination_path.exists():
        raise FileExistsError(f"Extraction destination already exists: {destination_path}")

    prefix_parts = _safe_archive_parts(strip_prefix) if strip_prefix else ()
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = Path(
        tempfile.mkdtemp(
            dir=destination_path.parent,
            prefix=f".{destination_path.name}.",
            suffix=".tmp",
        )
    )

    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            for member in archive:
                member_parts = _safe_archive_parts(member.name)
                if prefix_parts:
                    if member_parts[: len(prefix_parts)] != prefix_parts:
                        raise SourceIntegrityError(
                            f"Archive member is outside expected prefix: {member.name}"
                        )
                    member_parts = member_parts[len(prefix_parts) :]
                if not member_parts:
                    if member.isdir():
                        continue
                    raise SourceIntegrityError(
                        f"Archive member has no output path: {member.name}"
                    )

                output_path = staging_path.joinpath(*member_parts)
                if member.isdir():
                    output_path.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise SourceIntegrityError(
                        f"Archive contains unsupported member: {member.name}"
                    )

                input_file = archive.extractfile(member)
                if input_file is None:
                    raise SourceIntegrityError(
                        f"Could not read archive member: {member.name}"
                    )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with input_file, output_path.open("xb") as output_file:
                    shutil.copyfileobj(input_file, output_file)

        os.replace(staging_path, destination_path)
        return destination_path
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise


def fetch_source(
    source: SourceArtifact,
    data_root: Path | str,
    *,
    timeout_seconds: float,
    opener: UrlOpener = urllib.request.urlopen,
) -> Path:
    destination = Path(data_root) / source.relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == source.sha256:
        return destination

    temporary_path: Path | None = None

    try:
        with opener(source.url, timeout=timeout_seconds) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                digest = hashlib.sha256()
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(chunk)
                    temporary_file.write(chunk)

        actual_sha256 = digest.hexdigest()
        if actual_sha256 != source.sha256:
            raise SourceIntegrityError(
                f"Checksum mismatch for {source.name}: expected {source.sha256}, "
                f"got {actual_sha256}"
            )

        os.replace(temporary_path, destination)
        return destination
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise