"""Console helpers. Every script in scripts/ calls utf8_stdout() first.

Windows terminals default to an old code page (cp1252) that cannot print ₹ or Hindi, and Python
crashes with UnicodeEncodeError when it tries. reconfigure() switches the streams to UTF-8.
"""

import sys


def utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
