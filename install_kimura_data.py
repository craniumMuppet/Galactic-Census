#!/usr/bin/env python3
"""Install the author's unmodified Kimura--Ikoma (2022) numerical tables.

This downloader retrieves a *fixed upstream commit*, checks the four nested ZIPs
against the exact Git blob IDs in that commit, and atomically saves the upstream
source archive. Data are not copied into the distributed source repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
import zipfile
from typing import Callable

UPSTREAM_REPOSITORY = "https://github.com/TadahiroKimura/Kimura-Ikoma2022"
# The upstream repository had one commit when this integration was verified.
# GitHub accepts this unique, immutable short commit identifier in archive URLs.
UPSTREAM_COMMIT = "7abb392"
UPSTREAM_ARCHIVE = (
    f"https://github.com/TadahiroKimura/Kimura-Ikoma2022/archive/{UPSTREAM_COMMIT}.zip"
)
TARGET = Path(__file__).resolve().parent / "Kimura-Ikoma2022-main.zip"
MAX_DOWNLOAD_BYTES = 110 * 1024 * 1024
MAX_NESTED_BYTES = 25 * 1024 * 1024
# Exact source content IDs from upstream commit 7abb392 (Git's SHA-1 blob IDs).
EXPECTED_BLOBS = {
    "01Msun.zip": "5288b8a45ed2f6230e303e516bbd72aa0c75c178",
    "03Msun.zip": "9cf03068c3a1d0c18056c00db85da04faeca010e",
    "03Msun_TI15.zip": "62a5f4441bec82aecbb38f57bff69af62941aced",
    "05Msun.zip": "e34de31903e18e965bac1074b56fb71b07f84cb3",
}


def _git_blob_id(raw: bytes) -> str:
    header = b"blob " + str(len(raw)).encode("ascii") + b"\x00"
    return hashlib.sha1(header + raw).hexdigest()


def validate_archive(payload: bytes) -> dict[str, str]:
    """Verify expected upstream data bytes; do not extract untrusted ZIP paths."""
    verified = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        relevant = {}
        for entry in archive.infolist():
            basename = Path(entry.filename).name
            if basename not in EXPECTED_BLOBS:
                continue
            if basename in relevant:
                raise ValueError(f"Duplicate expected source member: {basename}")
            if entry.file_size > MAX_NESTED_BYTES:
                raise ValueError(f"Source member too large: {basename}")
            relevant[basename] = entry
        missing = EXPECTED_BLOBS.keys() - relevant.keys()
        if missing:
            raise ValueError(f"Missing upstream tables: {', '.join(sorted(missing))}")
        for name, expected_blob in EXPECTED_BLOBS.items():
            raw = archive.read(relevant[name])
            got_blob = _git_blob_id(raw)
            if got_blob != expected_blob:
                raise ValueError(f"Source hash mismatch for {name}: {got_blob}")
            # Nested source ZIPs must themselves be structurally intact.
            with zipfile.ZipFile(io.BytesIO(raw)) as inner:
                error = inner.testzip()
                if error is not None:
                    raise ValueError(f"CRC failure in {name}: {error}")
            verified[name] = got_blob
    return verified


def download(
    url: str = UPSTREAM_ARCHIVE, *,
    progress: Callable[[int, int | None], None] | None = None,
) -> bytes:
    request = Request(url, headers={"User-Agent": "Galactic-Census-research-data-downloader/1.0"})
    chunks = []
    received = 0
    with urlopen(request, timeout=120) as response:
        length_header = response.headers.get("Content-Length")
        expected_size = int(length_header) if length_header and length_header.isdigit() else None
        if expected_size is not None and expected_size > MAX_DOWNLOAD_BYTES:
            raise ValueError("Upstream archive exceeds maximum permitted download size")
        if progress is not None:
            progress(0, expected_size)
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            received += len(block)
            if received > MAX_DOWNLOAD_BYTES:
                raise ValueError("Download exceeded 110 MiB limit")
            chunks.append(block)
            if progress is not None:
                progress(received, expected_size)
    if expected_size is not None and received != expected_size:
        raise IOError(f"Incomplete upstream download: received {received}, expected {expected_size} bytes")
    return b"".join(chunks)


def install(
    target: Path = TARGET, *, force: bool = False,
    payload: bytes | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    target = Path(target)
    if target.exists() and not force:
        # Never blindly trust an existing file just because its filename matches.
        validate_archive(target.read_bytes())
        print(f"Verified existing upstream data: {target}")
        return target
    if payload is None:
        print(f"Retrieving upstream commit {UPSTREAM_COMMIT} from {UPSTREAM_REPOSITORY}", flush=True)
        payload = download(progress=progress)
    hashes = validate_archive(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".kimura-", suffix=".zip", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Saved verified data: {target}")
    for name, blob_id in hashes.items():
        print(f"  {name}: {blob_id}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download again and replace an existing verified file")
    parser.add_argument("--target", type=Path, default=TARGET, help="Where to save the upstream snapshot ZIP")
    args = parser.parse_args()
    install(args.target, force=args.force)


if __name__ == "__main__":
    main()
