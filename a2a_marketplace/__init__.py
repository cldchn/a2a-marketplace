"""Package init. Loads `.env` once so `ANTHROPIC_API_KEY` is available without
relying on process inheritance of a `setx`-style environment variable (Windows
only applies those to processes started after the `setx` call).

`load_dotenv()` never overrides an already-set environment variable, so an
exported key still wins.
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()
