"""Download the UCI Student Performance dataset into data/raw/ without modifying raw data."""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src.config import get_logger, load_params, resolve_project_path

logger = get_logger(__name__)

DEFAULT_UCI_URL = (
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
)


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_target_from_zip(
    zip_bytes: bytes,
    target_filename: str,
    destination: Path,
) -> bool:
    """Extract a target CSV from a zip archive, supporting nested zip files."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for member in archive.namelist():
            if Path(member).name == target_filename:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(member))
                return True
        for member in archive.namelist():
            if member.lower().endswith(".zip"):
                nested_bytes = archive.read(member)
                if _extract_target_from_zip(nested_bytes, target_filename, destination):
                    return True
    return False


def download_uci_dataset(
    url: str | None = None,
    output_path: str | Path | None = None,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download and extract student-mat.csv from the UCI ML Repository.

    Raw data bytes are written verbatim without any modification.
    """
    params = load_params()
    data_cfg = params.get("data", {})
    dataset_url = url or data_cfg.get("dataset_url", DEFAULT_UCI_URL)
    target_path = resolve_project_path(
        output_path or data_cfg.get("raw_file", "data/raw/student-mat.csv")
    )

    if target_path.exists() and not force:
        logger.info(
            "Raw dataset already exists at %s (sha256=%s). Use --force to re-download.",
            target_path,
            compute_sha256(target_path),
        )
        return target_path

    logger.info("Downloading UCI Student Performance dataset from %s", dataset_url)
    try:
        request = urllib.request.Request(
            dataset_url,
            headers={"User-Agent": "StudentPerformancePrediction/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            archive_bytes = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Failed to download UCI dataset from {dataset_url}: {exc}"
        ) from exc

    extracted = _extract_target_from_zip(
        archive_bytes, target_path.name, target_path
    )
    if not extracted:
        raise FileNotFoundError(
            f"Could not locate '{target_path.name}' inside downloaded archive from {dataset_url}"
        )

    sha256 = compute_sha256(target_path)
    logger.info("Saved raw dataset to %s (sha256=%s)", target_path, sha256)
    return target_path


def main() -> None:
    """CLI entrypoint for downloading the raw UCI dataset."""
    parser = argparse.ArgumentParser(
        description="Download UCI Student Performance Mathematics dataset (student-mat.csv)."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Override dataset archive URL.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Override output CSV path (default from params.yaml).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if raw CSV already exists.",
    )
    args = parser.parse_args()
    download_uci_dataset(url=args.url, output_path=args.output, force=args.force)


if __name__ == "__main__":
    main()
