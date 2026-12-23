"""Download and extract the Vietnam Traffic Sign Detection dataset from Hugging Face.

Streams files directly into data/raw/ without populating the default Hugging Face cache,
extracts the zip archive, and removes the archive afterwards by default.
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

REPO_ID = "star092304/Traffic-sign-detection-VietNam"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
FILES_TO_DOWNLOAD = [
    "README.md",
    "classid.csv",
    "traffic-sign-detection-vietnam.zip",
]
CHUNK_SIZE = 1024 * 1024  # 1 MB


def download_file(url: str, dest: Path, force: bool = False) -> None:
    """Stream-download a single file from Hugging Face directly to dest."""
    if dest.exists() and not force:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    with requests.get(url, stream=True, timeout=(15, 120), allow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with (
            open(tmp_path, "wb") as f,
            tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {dest.name}",
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    tmp_path.replace(dest)
    print(f"[ok] Saved {dest} ({dest.stat().st_size:,} bytes)")


def safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Safely extract zip contents into extract_dir (guarding against path traversal)."""
    extract_dir_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in members:
            target = (extract_dir / member.filename).resolve()
            if not str(target).startswith(str(extract_dir_resolved)):
                raise ValueError(f"Unsafe zip member path: {member.filename}")

        for member in tqdm(members, desc=f"Extracting {zip_path.name}", unit="file"):
            zf.extract(member, extract_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and extract star092304/Traffic-sign-detection-VietNam into data/raw."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Target directory for raw dataset files (default: data/raw)",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded .zip archive after extraction (default: delete to save ~905 MB)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-extraction even if files already exist",
    )
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check if already extracted (look for train/val/test folders anywhere under raw_dir)
    existing_splits = list(raw_dir.rglob("train/images"))
    if existing_splits and not args.force:
        print(f"[skip] Dataset appears already extracted at: {existing_splits[0].parent.parent}")
        return

    for filename in FILES_TO_DOWNLOAD:
        url = f"{BASE_URL}/{filename}"
        download_file(url, raw_dir / filename, force=args.force)

    zip_path = raw_dir / "traffic-sign-detection-vietnam.zip"
    if zip_path.exists():
        safe_extract_zip(zip_path, raw_dir)
        if not args.keep_zip:
            zip_path.unlink()
            print(f"[clean] Removed archive {zip_path.name}")
        else:
            print(f"[keep] Retained archive {zip_path}")

    # Clean up macOS __MACOSX artifacts if present in the zip
    macosx_dir = raw_dir / "__MACOSX"
    if macosx_dir.exists() and macosx_dir.is_dir():
        shutil.rmtree(macosx_dir)
        print("[clean] Removed __MACOSX metadata folder")

    # Summary of top-level structure
    print("\nExtracted structure under", raw_dir.resolve())
    for p in sorted(raw_dir.iterdir()):
        kind = "DIR " if p.is_dir() else "FILE"
        print(f"  [{kind}] {p.name}")


if __name__ == "__main__":
    main()
