r"""List the SWDE archives and unpack only a subset: the first N pages per site plus all ground truth.

    .venv\Scripts\python scripts\extract_swde.py                  # list only: sizes, nothing written
    .venv\Scripts\python scripts\extract_swde.py --extract        # unpack 150 pages/site + ground truth
    .venv\Scripts\python scripts\extract_swde.py --extract --pages-per-site 300

Run scripts/fetch_swde.py --confirm first. Uses Windows' built-in tar.exe (bsdtar), which reads 7z.
Refuses to extract if the selection is bigger than --max-bytes (default 1.5 GB).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from drift.console import utf8_stdout  # noqa: E402
from drift.swde import PAGE_DIR_RE  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from fetch_swde import ARCH, ARCHIVES, OUT  # noqa: E402

TAR = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
# bsdtar -tv line: perms links owner group SIZE month day year-or-time NAME
LISTING_RE = re.compile(r"^\S+\s+\d+\s+\S+\s+\S+\s+(?P<size>\d+)\s+\S+\s+\d+\s+\S+\s(?P<name>.+)$")
LICENCE_RE = re.compile(r"licen[cs]e|copying|copyright|terms|readme|notice", re.IGNORECASE)


def tar(*args: str) -> str:
    return subprocess.run([str(TAR), *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def listing(archive: Path) -> list[tuple[str, int]]:
    """(name, uncompressed size) for every FILE in the archive. Cross-checked against tar -t."""
    entries = []
    for line in tar("-tvf", str(archive)).splitlines():
        if not line.strip() or line.startswith("d"):
            continue   # skip directories
        m = LISTING_RE.match(line)
        if not m:
            raise SystemExit(f"Cannot parse listing line in {archive.name}: {line!r}")
        entries.append((m["name"], int(m["size"])))
    plain = [n for n in tar("-tf", str(archive)).splitlines() if n.strip() and not n.endswith("/")]
    if sorted(plain) != sorted(n for n, _ in entries):
        raise SystemExit(f"{archive.name}: verbose and plain listings disagree; not trusting the sizes")
    return entries


def select(entries: list[tuple[str, int]], pages_per_site: int) -> list[tuple[str, int]]:
    """All ground-truth .txt files, the first N .htm pages (by name) of each site folder, licence-like files."""
    by_site: dict[str, list[tuple[str, int]]] = {}
    chosen = []
    for name, size in entries:
        path = PurePosixPath(name)
        if path.suffix == ".htm" and PAGE_DIR_RE.match(path.parent.name):
            by_site.setdefault(str(path.parent), []).append((name, size))
        elif path.suffix == ".txt" or LICENCE_RE.search(path.name):
            chosen.append((name, size))
    for pages in by_site.values():
        chosen.extend(sorted(pages)[:pages_per_site])
    return chosen


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="List and partly unpack SWDE")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--pages-per-site", type=int, default=150)
    ap.add_argument("--max-bytes", type=float, default=1.5e9)
    args = ap.parse_args()

    total_files = total_bytes = sel_files = sel_bytes = 0
    plan: dict[str, list[str]] = {}
    licence_like: list[str] = []
    print(f"{'archive':<16}{'files':>8}{'uncompressed':>16}{'selected files':>16}{'selected bytes':>16}")
    for name, _, _ in ARCHIVES:
        entries = listing(ARCH / name)
        chosen = select(entries, args.pages_per_site)
        plan[name] = [n for n, _ in chosen]
        licence_like += [f"{name}: {n}" for n, _ in entries if LICENCE_RE.search(PurePosixPath(n).name)]
        a, b = len(entries), sum(s for _, s in entries)
        c, d = len(chosen), sum(s for _, s in chosen)
        total_files += a; total_bytes += b; sel_files += c; sel_bytes += d
        print(f"{name:<16}{a:>8,}{b:>16,}{c:>16,}{d:>16,}")
    print(f"{'TOTAL':<16}{total_files:>8,}{total_bytes:>16,}{sel_files:>16,}{sel_bytes:>16,}")
    print(f"Uncompressed total {total_bytes / 1e9:.2f} GB; selection {sel_bytes / 1e6:.1f} MB "
          f"({args.pages_per_site} pages/site + all ground truth)")
    print("Licence-like file names inside the archives:", licence_like or "none")

    if not args.extract:
        print("List only. Re-run with --extract to unpack the selection.")
        return 0
    if sel_bytes > args.max_bytes:
        print(f"STOP: selection {sel_bytes:,} bytes is over the limit {args.max_bytes:,.0f}. Ask the owner.")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    for name, members in plan.items():
        # Pass member names through a file (-T) because there are thousands of them.
        with tempfile.NamedTemporaryFile("w", suffix=".lst", delete=False, encoding="utf-8", newline="\n") as f:
            f.write("\n".join(members) + "\n")
            members_file = f.name
        try:
            tar("-xf", str(ARCH / name), "-C", str(OUT), "-T", members_file)
        finally:
            os.unlink(members_file)
        print(f"  {name}: extracted {len(members):,} files")

    on_disk = files = 0
    for dirpath, dirnames, filenames in os.walk(OUT):
        if Path(dirpath) == ARCH:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if Path(dirpath, d) != ARCH]
        for fn in filenames:
            on_disk += os.path.getsize(os.path.join(dirpath, fn))
            files += 1
    print(f"On disk after unpacking (archives not counted): {files:,} files, {on_disk:,} bytes ({on_disk / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
