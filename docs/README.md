# Design notes

Specifications and design notes for the code in `src/tkfdp/`, which cites
several of them by path. They are kept beside the code rather than with the
manuscripts, so a reader of a module can reach the derivation behind it.

Some of them give a command naming `experiments/`, a directory this repository
does not have: the experiment drivers, the sweeps and the result files live in
a separate private repository, together with the manuscripts. The dependency
runs one way, so nothing in `src/tkfdp/` needs them. Read such a command as a
record of how a figure was produced, not as something to run from a clone.

`dynfield_runbook.md` is the exception worth naming: it is a runbook, so almost
everything in it is a command, and most of those commands are not reproducible
from this repository alone.
