# TKF-DP

A cherry-trained, indel-aware Potts coevolution model: the reference
implementation, with the specification it is written against.

> **Maraschino: TKF-DP** (Holmes & Large)
> bioRxiv preprint: **[BIORXIV/2026/725674](https://www.biorxiv.org/)**

## What is here

| | |
|---|---|
| `src/tkfdp/` | the library: the TKF-DP MCMC sampler, the Potts-atom DP, the EM warmup, the dynamic-field coupling model |
| `tests/` | the test suite |
| `docs/` | design notes, the mathematics, and runbooks for the code |
| `math-paper/supplement.tex` | the specification, built with `cd math-paper && bash build.sh` |
| `data/external/` | a few small third-party reference rate matrices |

The experiments, the figure and table scripts, the fitted parameters and the
result files are in a repository of their own,
[evoldoers/tkf-dp-paper](https://github.com/evoldoers/tkf-dp-paper). The
manuscripts are in a private one. The dependency runs one way: experiment
scripts import `tkfdp`, and nothing in the library imports anything from them.

## Installing

```bash
pip install -e .
```

`tkfdp` builds on [`tkfmixdom`](https://github.com/evoldoers/tkf-mixdom) for
the TKF92 pair HMM, its banded forward-backward and its state codes:

```bash
pip install 'tkfmixdom @ git+https://github.com/evoldoers/tkf-mixdom#subdirectory=python'
```

For a side-by-side development checkout instead, point `TKFMIXDOM_ROOT` at its
`python/` directory. `src/tkfdp/_deps.py` resolves it either way, preferring
the installed package.

## Running the tests

```bash
PYTHONPATH=src python -m pytest tests/
```

Five tests want a BAliBASE corpus and skip without one; the rest run on the
fixtures in `tests/data/`.

## Related

- [evoldoers/tkf-mixdom](https://github.com/evoldoers/tkf-mixdom) — the TKF91,
  TKF92, MixFrag and MixDom library this one builds on, and the TKF-MixDom
  White Paper
- [evoldoers/tkf-dp-paper](https://github.com/evoldoers/tkf-dp-paper) — the
  experiments, analysis and results for MBE papers 2 and 3
- [evoldoers/tkf-mixdom-paper](https://github.com/evoldoers/tkf-mixdom-paper) —
  the same for the TKF-MixDom papers
- [evoldoers/bio-datasets](https://github.com/evoldoers/bio-datasets) — fetch
  scripts for Pfam, BAliBASE and OXBench; no corpora are bundled
- [tkfdp.net](https://tkfdp.net/) — the papers and the typeset specification

## License

MIT. See [LICENSE](LICENSE).
