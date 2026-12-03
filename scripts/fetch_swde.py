r"""Download and unpack SWDE from the woailaosang/swde GitHub mirror, pinned to one commit.

Without --confirm it only prints the plan and downloads nothing.
    .venv\Scripts\python scripts\fetch_swde.py             # show plan
    .venv\Scripts\python scripts\fetch_swde.py --confirm   # download ~207 MB, verify, unpack

Archives go to data/raw/swde/archives/, unpacked files to data/raw/swde/. Both are gitignored.
A file already on disk with the right checksum is not downloaded again (that is the cache).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from drift.console import utf8_stdout  # noqa: E402

COMMIT = "e9b60dbbcb899d70e813e8b899b84e3540d540da"   # woailaosang/swde master, 2021-07-06
BASE = f"https://raw.githubusercontent.com/woailaosang/swde/{COMMIT}/swde/sourceCode/sourceCode/"
# (file name, size in bytes, git blob SHA-1) as listed by the GitHub API for that commit.
ARCHIVES = [
    ("auto.7z", 15380590, "daf9684f4e8b11af54c90891004b3f554e73e13a"),
    ("book.7z", 58095795, "9be810d143296c7df1575724f92c752542d52acb"),
    ("camera.7z", 8043333, "6af15b5c3878d0ca503d3fe2cdda70136d995d86"),
    ("groundtruth.7z", 2766024, "e70630251b62e1836728f09a59d089da8378838e"),
    ("job.7z", 17631529, "f4ce64bf1ae580e951c711ccf482850aeb7140b5"),
    ("movie.7z", 34838817, "70ab72a557fa99050058c6bafaf041c3c9f3d34e"),
    ("nbaplayer.7z", 5674557, "8dc54ce01066c6a6e52a5dca45f354c0f2ab2302"),
    ("restaurant.7z", 50020553, "beb9b4d155ee3f0ab24cd9db41fc411f424aaf21"),
    ("university.7z", 14793527, "5edbbeff2f8bb17a2b53670b2620dbf622808ee5"),
]
OUT = ROOT / "data" / "raw" / "swde"
ARCH = OUT / "archives"


def git_blob_sha(path: Path) -> str:
    """Git's checksum of a file: SHA-1 of b"blob <size>\\0" + contents. Matches the GitHub API."""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_good(path: Path, size: int, sha: str) -> bool:
    return path.exists() and path.stat().st_size == size and git_blob_sha(path) == sha


def download(name: str, size: int, sha: str) -> None:
    dest = ARCH / name
    if is_good(dest, size, sha):
        print(f"  {name}: already downloaded and verified")
        return
    tmp = dest.with_suffix(".part")
    t0 = time.time()
    with requests.get(BASE + name, stream=True, timeout=60, headers={"User-Agent": "selector-repair-research"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    if not is_good(dest, size, sha):
        raise SystemExit(f"  {name}: CHECKSUM MISMATCH after download, file kept at {dest} for inspection")
    print(f"  {name}: {size / 1e6:.1f} MB in {time.time() - t0:.0f} s, checksum OK")


def unpack(name: str) -> None:
    """Windows 10/11 ships bsdtar (C:\\Windows\\System32\\tar.exe), which can read 7z archives."""
    tar = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
    subprocess.run([str(tar), "-xf", str(ARCH / name), "-C", str(OUT)], check=True)
    print(f"  {name}: unpacked")


def dir_size(path: Path) -> tuple[int, int]:
    total = files = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
            files += 1
    return total, files


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Download and unpack SWDE")
    ap.add_argument("--confirm", action="store_true", help="actually download (otherwise just print the plan)")
    args = ap.parse_args()
    total = sum(s for _, s, _ in ARCHIVES)
    print(f"Source: {BASE}")
    print(f"{len(ARCHIVES)} archives, {total:,} bytes ({total / 1e6:.1f} MB) -> {ARCH}")
    if not args.confirm:
        print("Plan only. Re-run with --confirm to download.")
        return 0
    ARCH.mkdir(parents=True, exist_ok=True)
    print("Downloading:")
    for name, size, sha in ARCHIVES:
        download(name, size, sha)
    print("Unpacking:")
    for name, _, _ in ARCHIVES:
        unpack(name)
    unpacked, n_files = dir_size(OUT)
    archives, _ = dir_size(ARCH)
    print(f"On disk: {unpacked - archives:,} bytes ({(unpacked - archives) / 1e6:.1f} MB) unpacked "
          f"in {n_files - len(ARCHIVES):,} files, plus {archives / 1e6:.1f} MB of archives")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
