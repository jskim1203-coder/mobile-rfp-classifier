"""Download public SAM.gov Contract Opportunities bulk files.

Usage (from the project folder):
    uv run python -m mobile_rfp_classifier.download                  # current file only
    uv run python -m mobile_rfp_classifier.download FY2024 FY2025 FY2026
    uv run python -m mobile_rfp_classifier.download current FY2026

Why a script instead of downloading by hand:
- Reproducibility: anyone who clones the repo can rebuild the exact same raw data.
- Provenance: for each file we record *when* it was downloaded, the server's
  last-modified date and a SHA-256 fingerprint, saved as `<file>.meta.json`.
- Robustness: the archive files are ~1 GB each. If the connection drops, the next
  run (or the automatic retry) resumes from where it stopped instead of starting over.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://s3.amazonaws.com/falextracts/Contract%20Opportunities"
CURRENT_URL = f"{BASE_URL}/datagov/ContractOpportunitiesFullCSV.csv"
ARCHIVE_URL = f"{BASE_URL}/Archived%20Data/{{fy}}_archived_opportunities.csv"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CHUNK_SIZE = 1024 * 1024  # read 1 MB at a time so we never hold the whole file in memory
MAX_ATTEMPTS = 20         # retries per file; each retry resumes, so nothing is lost
RETRY_WAIT_SECONDS = 30
USER_AGENT = "mobile-rfp-classifier/0.1"


def resolve_target(name: str) -> tuple[str, Path]:
    """Map a command-line name ('current' or 'FY2024') to (url, local path)."""
    if name.lower() == "current":
        return CURRENT_URL, RAW_DIR / "ContractOpportunitiesFullCSV.csv"
    fy = name.upper()
    if not (fy.startswith("FY") and fy[2:].isdigit() and len(fy) == 6):
        raise SystemExit(f"Unknown target {name!r}: use 'current' or a fiscal year like FY2025")
    return ARCHIVE_URL.format(fy=fy), RAW_DIR / f"{fy}_archived_opportunities.csv"


def head(url: str) -> tuple[int, str | None]:
    """Ask the server for the file's size and last-modified date without downloading it."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0)), r.headers.get("Last-Modified")


def fetch_once(url: str, part: Path, total: int, last_modified: str | None) -> None:
    """Download (or continue downloading) into `part`. Raises on network errors."""
    have = part.stat().st_size if part.exists() else 0
    if total and have == total:
        return  # already complete from an earlier run; nothing left to fetch
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
        # If-Range: "only send the rest if the file hasn't changed since last-modified;
        # otherwise send the whole new file". That stops us from gluing two versions together.
        if last_modified:
            headers["If-Range"] = last_modified

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status == 200:
            print("  Server sent the full file (it changed or can't resume): starting over.")
            have = 0
            mode = "wb"
        else:
            mode = "ab" if have else "wb"
            if have:
                print(f"  Resuming at {have / 1e6:,.0f} MB")
        with open(part, mode) as f:
            done = have
            started = time.time()
            while chunk := r.read(CHUNK_SIZE):
                f.write(chunk)
                done += len(chunk)
                rate = (done - have) / max(time.time() - started, 1e-6) / 1e6
                if total:
                    print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB "
                          f"({done / total * 100:4.1f}%)  {rate:.2f} MB/s   ", end="", flush=True)
    print()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, dest: Path | None = None, replace: bool = False) -> dict | None:
    url, default_dest = resolve_target(name)
    dest = dest or default_dest
    if dest.exists() and not replace:
        print(f"[{name}] {dest.name} already exists, skipping. Delete it first for a fresh copy.")
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")  # temp name; renamed only when complete
    total, last_modified = head(url)
    print(f"[{name}] {url}\n  size {total / 1e6:,.0f} MB, last modified {last_modified}")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            fetch_once(url, part, total, last_modified)
            if total and part.stat().st_size != total:
                raise IOError(f"size mismatch: {part.stat().st_size} != {total}")
            break
        except (OSError, http.client.HTTPException) as e:  # covers network errors, timeouts, cut-offs
            print(f"\n  Attempt {attempt}/{MAX_ATTEMPTS} failed: {e}")
            if attempt == MAX_ATTEMPTS:
                raise SystemExit(f"[{name}] giving up. Run the command again to resume.")
            time.sleep(RETRY_WAIT_SECONDS)

    print("  Computing SHA-256 fingerprint...")
    metadata = {
        "target": name,
        "source_url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_last_modified": last_modified,
        "size_bytes": part.stat().st_size,
        "sha256": sha256_of(part),
    }
    part.replace(dest)
    Path(f"{dest}.meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"  Saved {dest.name}")
    return metadata


def main() -> None:
    targets = sys.argv[1:] or ["current"]
    for name in targets:
        download(name)
    print("All done.")


if __name__ == "__main__":
    main()
