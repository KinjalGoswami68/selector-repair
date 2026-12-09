r"""Run the Kaggle CLI with the Windows certificate store (truststore), because Avast re-signs HTTPS.

    .venv\Scripts\python scripts\kaggle_cli.py datasets list --mine

Same arguments as the `kaggle` command. Verification stays ON; only the trusted roots change.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from drift.console import utf8_stdout  # noqa: E402
from drift.net import use_system_certificates  # noqa: E402


def main() -> int:
    utf8_stdout()
    use_system_certificates()
    from kaggle.cli import main as kaggle_main
    sys.argv = ["kaggle", *sys.argv[1:]]
    return kaggle_main() or 0


if __name__ == "__main__":
    raise SystemExit(main())
