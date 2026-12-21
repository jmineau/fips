# Contributing to fips

Thank you for considering contributing to fips! We welcome contributions from the community.

This project is developed with the help of AI coding agents, directed and
reviewed by the maintainer, who owns the design and the science. If you
contribute with an agent, [AGENTS.md](AGENTS.md) at the repository root is
the orientation file it should read.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/fips.git
   cd fips
   ```
3. Install system tools:
   - [uv](https://docs.astral.sh/uv/getting-started/installation/) - Environment and dependency management
   - [just](https://just.systems/) (the task runner) comes with the dev tools: `uv run just ...`

4. Install dependencies:
   ```bash
   # Using uv (recommended - faster):
   uv sync  # fips, its extras, and the dev tools

   # OR using pip:
   pip install --group dev -e .
   ```

5. Install pre-commit hooks:
   ```bash
   # If using uv:
   uv run pre-commit install

   # Or with activated venv/without uv:
   pre-commit install
   ```

## Development Workflow

1. Create a new branch for your feature or bugfix:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and ensure they follow our coding standards:
   - Code is formatted with ruff
   - All tests pass
   - New features include tests
   - Documentation is updated if needed

3. Run quality checks:
   ```bash
   just quality-check
   ```

4. Run test suite:
   ```bash
   just test
   # Or directly: uv run pytest
   ```
   This also runs the `>>>` examples in the docstrings under `src/`.
   To test with every dependency at the minimum `pyproject.toml` declares (CI does
   this in its "minimum dependencies" job), run `just sync-floors`, then `just test`.

5. Build the docs when you change them or a public docstring:
   ```bash
   just build-docs
   ```
   Every example runs at build time, so a failing example fails the build;
   notebooks under `docs/tutorials/` are committed without outputs;
   and warnings are errors.

   `tests/test_pkg.py` pins the public signatures. When you change one on
   purpose, run `FIPS_WRITE_SIGNATURES=1 pytest tests/test_pkg.py` and commit
   `tests/data/public_signatures.txt`.

6. Run pre-commit checks:
   ```bash
   just pre-commit
   # Or directly: uv run pre-commit run --all-files
   ```

7. Commit your changes:
   ```bash
   git add .
   git commit -m "fix(matrix): keep labels when slicing"  # Conventional Commits
   ```

8. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

9. Open a Pull Request on GitHub

## Adding a method

A module `methods/<name>.py` with three things: its options (a frozen dataclass
with a `gamma` field, values checked in `__post_init__`, each field documented in the
class), its solution (answers `posterior.Solution`, whose docstring is the contract: the
attributes every solution has, and the optional ones a method adds only if it can; an attribute
it lacks raises `fips.UnavailableError`; `with_data` takes a `seed`, which `trials` gives
each trial when the options have one, so every solution the method can return takes it,
the analytic one too), and a function `(problem, options) -> Posterior`. Add a line to
`_METHODS` in `methods/__init__.py`, the options class to `docs/reference/posterior.rst`
and the name to the table in `docs/guides/methods.rst` (`tests/test_method_docs.py`
fails until each is there). **A solve has a `seed` (an int, in its options), a draw takes an
`rng`** (`int | Generator | None`, through `np.random.default_rng`): `sample`, `simulate`,
`ensemble`, `trials`, `taylortest`, `dottest`, `Hierarchical.sample`. **The same kind of argument has one
name, in one place**: a number of draws is `n` (always given), an aggregation is `W` and a known
`truth` is keyword-only. `W` is keyword-only where something else comes first (`n`, a world, `by`:
`sample`, `trials`, `recovery`, `data_worth`, `candidate_worth`), and is the first positional argument of
a method that has nothing before it (`cov`, `averaging_kernel`, `chains`, `diagnostics`, `to_inference_data`,
`uncertainty`, `Covariance.aggregate`, `Problem.aggregate`, and `Hierarchical`'s `cov`, `chains`, `diagnostics`
and `uncertainty`). `tests/data/public_signatures.txt` holds the signature of each public callable of `fips`, `fips.distributions`, `fips.aggregate`,
`fips.linalg`, `fips.covariance` (and its `distances`) and `fips.visualization`, and each method's options class; a change to one
regenerates it with `FIPS_WRITE_SIGNATURES=1 pytest tests/test_pkg.py`. **A method's default options on a linear, unbounded
problem give the analytic posterior** (`"bounded"` with no finite bound and
`"gauss_newton"` with an operator return the analytic solution itself):
`tests/test_oracle.py` runs every registered method, with its defaults, against the closed-form posterior and the
permutation test, except one registered `exact=False` (`"ensemble"`), held instead
to its update's exactness for its own covariance and a `1/sqrt(N)` curve (`tests/test_ensemble.py`);
an iterative one is solved with its `_Method.oracle` options, held at its `oracle_rtol` (`"variational"`). A method that samples is held to exact answers in small cases
(`truncnorm`, integration; Monte Carlo errors counting autocorrelation), to the
truth's rank among its draws in its own world, and to wrong variants that fail
them (`tests/test_bounded.py`, `tests/test_gauss_newton.py`).

## Pull Request Guidelines

- Keep pull requests focused on a single feature or bugfix
- Write clear, descriptive commit messages
- Leave `CHANGELOG.md` alone: the release notes are drafted from the commit
  messages when the maintainer releases, so write each message as the line a
  user would read
- Ensure all tests pass
- Maintain or improve test coverage
- Update documentation as needed

## Reporting Bugs

When reporting bugs, please include:
- Your operating system and Python version
- Steps to reproduce the issue
- Expected behavior
- Actual behavior
- Any error messages or logs

## Feature Requests

We welcome feature requests! Please:
- Check if the feature has already been requested
- Provide a clear description of the feature
- Explain why it would be useful
- Consider submitting a pull request to implement it

## Questions?

If you have questions, please:
- Check existing issues and discussions
- Open a new issue with the "question" label
- Reach out to the maintainers

## Code of Conduct

Please be respectful and constructive in all interactions. We aim to maintain a welcoming and inclusive community.

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (MIT License).

## Releasing

The version comes from git tags (setuptools-scm), so there is no version string
to bump.

1. Write the changelog: `just changelog` drafts the entries from the commit
   messages since the last release. Edit them into `CHANGELOG.md` under
   `## [Unreleased]`, then rename that heading to `## [X.Y.Z] - YYYY-MM-DD` and
   start a new empty `## [Unreleased]` above it. Commit (`chore(release): cut X.Y.Z`)
   and push to `main`.
2. Run `just release X.Y.Z`. It checks that the tree is clean, that `main` is in
   sync with GitHub, and that the version is newer than every existing tag,
   then pushes the tag `vX.Y.Z`.
3. The Publish workflow builds the tag, uploads it to PyPI and creates the
   GitHub Release from the CHANGELOG section; Zenodo archives it. The
   Documentation workflow publishes its docs as `X.Y.Z/` in the version
   dropdown.

## Dependency updates

The versions of the GitHub Actions and the pre-commit hooks are pinned in the
workflows and `.pre-commit-config.yaml`. The template these files come from
bumps them each month, and they reach this project with the next `copier
update`; this project has no Dependabot configuration for them.

`uv.lock` (the dev tools and every dependency) is updated by the Upgrade lock
workflow alone, not by Dependabot, which would leave a package at its old
version when the newest release needs a newer Python than the oldest one this
project supports. On the 1st of each month the workflow runs `uv lock --upgrade`
(`uv.lock` then holds the newest release for each Python; it never raises the
minimum versions in `pyproject.toml`) and, when the lock changes, opens the pull
request `chore/lock-upgrade` (or updates it). GitHub does not start workflows on
a pull request that its own token opened, so the workflow starts every workflow
that can be run by hand (`workflow_dispatch`) on the branch itself; their results
show on the pull request. Merge it when they pass. You can also run it by hand: Actions > Upgrade
lock > Run workflow.

## Template

The tooling (CI workflows, pre-commit, justfile, packaging configuration) comes
from [jmineau/python-template](https://github.com/jmineau/python-template).
`.copier-answers.yml` records the template version; `copier update` pulls in
later template changes. Improvements that would help every package are best
made in the template.
