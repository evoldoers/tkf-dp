"""Make the `tkfmixdom` package importable.

`tkfmixdom` is a separate library, at github.com/evoldoers/tkf-mixdom. It is a
genuine dependency of this one: eight modules here build on its TKF92 pair HMM,
its banded forward-backward and its state codes.

Normally it is installed and a plain ``import tkfmixdom`` works, which is what
this checks first. Seven modules used to skip that check and unconditionally
put ``~/tkf-mixdom/python`` on ``sys.path``, which assumed a checkout at one
path in one person's home directory and so was wrong for everybody else. The
path is kept, but only as a fallback for a side-by-side development checkout,
and ``TKFMIXDOM_ROOT`` overrides it.

Call :func:`ensure_tkfmixdom` before importing anything from ``tkfmixdom``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

__all__ = ["ensure_tkfmixdom"]

_done = False


def ensure_tkfmixdom() -> None:
    """Import-time guard: leave `tkfmixdom` importable, or raise saying why not.

    Does nothing if the package is already importable, which is the installed
    case and the one to prefer.

    Raises:
        ImportError: if it is neither installed nor found in a development
            checkout, with what to do about it.
    """
    global _done
    if _done or importlib.util.find_spec("tkfmixdom") is not None:
        _done = True
        return

    candidates = []
    env = os.environ.get("TKFMIXDOM_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.append(Path.home() / "tkf-mixdom" / "python")

    for root in candidates:
        if (root / "tkfmixdom").is_dir():
            sys.path.insert(0, str(root))
            _done = True
            return

    raise ImportError(
        "tkfdp needs the tkfmixdom package, which is not installed and was not "
        "found in a development checkout. Either install it:\n"
        "    pip install 'tkfmixdom @ git+https://github.com/evoldoers/"
        "tkf-mixdom#subdirectory=python'\n"
        "or point TKFMIXDOM_ROOT at the python/ directory of a checkout. "
        "Looked in: " + ", ".join(str(c) for c in candidates)
    )
