# Contributing to liquidus

Thanks for considering a contribution. liquidus is a small project with one unusual rule: **every claim
about the model is backed by a reproducible number.** The guidelines below exist to keep it that way.

## Ways to contribute

| You have... | Do this |
|---|---|
| a bug (crash, wrong data, wrong number) | open an issue with the *Bug report* template |
| an idea to improve the model | open an issue with the *Model proposal* template first; discuss before coding |
| a new data source (exchange, archive) | open an issue: coverage, license, how it compares with existing data |
| a better baseline | very welcome: a stronger baseline makes the validation more honest |
| documentation fixes | open a pull request directly |
| a question | open a discussion or an issue labelled *question* |

Good first contributions: tests for edge cases in `data/`, clearer docstrings, more exchanges'
leverage tables, and checking the validation on coins we have not scored yet (post the output of
`liquidus evaluate --coins YOURCOIN`).

## Development setup

```bash
git clone https://github.com/bunyaminAkcay/liquidus.git
cd liquidus
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,chd]"
ruff check . && ruff format --check . && pytest -q
```

The test suite needs no network and no data; it runs in a few seconds. Validation runs need data; see the
README's *Reproducing the validation*. Point `LIQUIDUS_DATA` at a directory outside the repository.

## Rules for model changes

These apply to any change that alters what the model outputs (simulation, kernel, closure, fitting,
calibration, inputs).

1. **Discuss first.** Open a *Model proposal* issue: what you change, why it should help, and what result
   would prove you wrong. Writing the pass/fail rule down before running the test is what makes a result
   believable.
2. **Show the numbers.** Run `liquidus evaluate --coins fit` and `--coins holdout` before and after, on the
   same window, and paste both tables. An improvement must hold on the hold-out coins and its 95 %
   confidence interval must not include zero. Gains inside the noise are not accepted, even if they look
   consistent.
3. **No look-ahead.** A prediction for an hour may only use information available before that hour (the
   daily calibration only uses earlier days). Real liquidations are a fitting target and a calibration
   input; they must never become a predictor of the same period.
4. **Simpler wins ties.** If two versions score the same, the one with fewer parameters is preferred.
5. **v1 is frozen.** `tests/test_v1_golden.py` pins v1's simulation output to the frozen research code.
   A change that breaks it is not a v1 fix but a new model version (`models/v2/`), with its own
   validation and its own freeze. Pure refactors must keep the golden test passing unchanged.
6. **Report misses.** If a well-motivated idea does not improve the score, a short write-up in the issue is
   still a contribution: it saves the next person from trying it.

## Code style

- English everywhere: code, comments, docstrings, commit messages, documentation.
- `ruff` for linting and formatting (line length 120); CI rejects unformatted code.
- Type hints on public functions; docstrings explain *why* and the units (log price, hours, base asset).
- Numerical hot loops go in `numba` (`model/simulate.py`); keep everything else plain numpy / pandas.
- No new runtime dependency without discussion; optional features go into extras (`[chd]`, `[server]`).
- Never commit data, API keys or `.env` files.

## Pull request checklist

- [ ] Linked issue (for anything beyond a small fix)
- [ ] `ruff check .`, `ruff format --check .` and `pytest -q` pass
- [ ] New code has tests; bug fixes have a test that failed before the fix
- [ ] For model changes: before/after `liquidus evaluate` tables for both coin sets
- [ ] Docs updated (README, whitepaper or docstrings) if behaviour changed
- [ ] CLA signed (see below)

Keep pull requests focused: one change per PR is much easier to review and to validate.

## Contributor License Agreement

liquidus is licensed under the Elastic License 2.0. Before your first pull request can be merged you need
to sign the [Contributor License Agreement](CLA.md) once; the CLA bot asks you on your first pull request
and signing is a single comment on the pull request:
`I have read the CLA Document and I hereby sign the CLA`.

Why: the CLA lets the maintainer keep offering liquidus under its current license, change the license in
the future if needed, and use contributions in the hosted service at liquidus.app. You keep the
copyright of your contribution.

## Reporting security issues

Do not open a public issue for vulnerabilities in the server code. Email contact@liquidus.app instead.

## Code of conduct

Be kind, be specific, and argue with data. Personal attacks, harassment and spam lead to removal from the
project.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
