from __future__ import annotations

import os
import sys


def configure_recognition_console_streams() -> None:
    """Reconfigure stdout/stderr so printing recognized text never raises: UTF-8, or ASCII on
    Windows (safe for `conda run` capture), with unencodable characters backslash-escaped."""
    encoding = "ascii" if os.name == "nt" else "utf-8"
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding=encoding, errors="backslashreplace")
