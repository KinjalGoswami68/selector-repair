from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def test_every_script_sets_utf8_stdout():
    scripts = sorted(SCRIPTS.glob("*.py"))
    assert scripts, "no scripts found"
    for path in scripts:
        assert "utf8_stdout()" in path.read_text(encoding="utf-8"), f"{path.name} must call utf8_stdout()"
