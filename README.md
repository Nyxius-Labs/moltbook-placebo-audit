# moltbook-placebo-audit

Code, results and paper generator for "Whole-Sample Variability Measures Can Manufacture Return Gaps on Growing Platforms: A Placebo Audit of the Moltbook Shutdown Validation" (Yee and Crainic).

The paper audits the shutdown validation of a cadence rule that sorts Moltbook accounts into autonomous and human-influenced. The Moltbook Observatory Archive does not contain the shutdown, so the paper runs placebo audits on the archive.

## Layout
- `analysis/`: one script per result file. Each reads the archive through `run_rigor.prepare` and writes a JSON file to `results/`.
- `results/`: the JSON outputs that every number in the paper comes from.
- `build/build7.py`, `build/template_arxiv2.tex`: fills the paper template from `results/`. Run from the repository root: `python3 build/build7.py build/template_arxiv2.tex main.tex`.

## Data
The scripts expect the Moltbook Observatory Archive (SimulaMet/moltbook-observatory-archive on Hugging Face) under `data/data`, and the loader `scripts/run_rigor.py` from https://github.com/human-vc/moltbook-audit under `repo/scripts`. Neither is redistributed here. The result files contain aggregate statistics only, with no account identifiers.

## Reproducing
Run each script from the repository root, for example `python3 analysis/ci_bootstrap.py`. Scripts are deterministic (fixed seeds, accounts sorted by id) and reproduce the stored JSON to 1e-9 on the archive snapshot used in the paper (downloaded December 2026, cut to 28 January to 20 February 2026). The paper builder needs Python 3.12 or later.

## License
MIT.
