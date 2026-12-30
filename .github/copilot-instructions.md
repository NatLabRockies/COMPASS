# COMPASS Coding Agent Onboarding Guide

## 1. Project Summary
COMPASS automates discovery, extraction, and maintenance of energy infrastructure ordinances (state/local) using Large Language Models (LLMs), search/crawl tooling, and structured parsing/validation pipelines. It offers:
- Python pipeline (`compass process`) for end-to-end search → retrieval → parsing → validation → structured output.
- Rust crates: `infra-compass-db` (data storage helpers) and `infra-compass-cli` (querying/versioned ordinance data).
- Examples + docs for running extraction demos or local PDF parsing.

Primary outcomes: reproducible structured feature/value extraction and structured ordinance datasets for various ordinances.

## 2. Tech Stack Overview
- Python ≥ 3.12 (core orchestration, LLM calls, extraction & validation).
- Rust (data tooling & CLI distribution). Edition 2024.
- Environment management: **Pixi** (Conda-like) with feature-based environments (`ptest`, `pdev`, `rdev`, etc.). **Always** prefer Pixi over bare pip.
- Packaging/versioning: `setuptools_scm` (version in `compass/_version.py` generated dynamically by tags `vX.Y.Z`).
- Linting/Formatting: Ruff (configured in `pyproject.toml`). Line length 79 (72 for docstrings). Ruff also runs format check.
- Testing: Pytest (unit/integration separation), Coverage (HTML + XML). Rust uses Cargo tests + Clippy + fmt.
- CI: GitHub Actions workflows for Python (`ci-python.yml`), Rust (`ci-rust.yml`), docs, PyPI publishing.
- Docs: Sphinx with `pydata-sphinx-theme`. Build via Pixi task `python-docs` or Makefile (`make html`). Fail on warnings.
- Crawling/Search: Playwright + supplemental packages (rebrowser-playwright, camoufox, crawl4ai, tavily, ddgs, etc.).
- LLM Providers: OpenAI (core), Anthropic optional (`anthropic` extras). Configurable via API key environment variables.

## 3. High-Level Project Structure
```
compass/                Core Python package
  _cli/                 CLI entry points (script `compass`)
  extraction/           Parsing & feature extraction (solar, wind, small_wind)
  validation/           Post-extraction validation (content, graphs, location)
  services/             Abstractions for providers, queues, threading, LLM usage
  utilities/            Reusable helpers (IO, logging, enums, parsing, location)
  scripts/              Higher-level run/process automation helpers
  common/               Shared tree/base abstractions
  web/                  Crawling (website_crawl.py)
crates/                 Rust workspace (cli + db crates)
examples/               Executable tutorials & demo configs
docs/                   Sphinx docs + diagrams
tests/python/unit       Focused tests for utilities/extraction/services/etc.
tests/python/integration Integration tests for orchestrated runs
.github/workflows       CI definitions
Dockerfile              Multi-stage build (Pixi → production image)
pyproject.toml          Python deps, tasks, Ruff, coverage, Pixi config
Cargo.toml              Rust workspace definition
```

## 4. Environment & Commands Cheat Sheet
Always prefer Pixi run/tasks; they encode dependency constraints:
```
# Ad-hoc commands
pixi run <command>

# Python Unit tests / integration / all
pixi run -e pdev tests-u
pixi run -e pdev tests-i
pixi run -e pdev tests-p   # full

# Rust checks & tests
pixi install --frozen -e rdev
pixi run -e rdev cargo check --workspace --locked
pixi run -e rdev tests-r

# Build docs
pixi run -e pdoc python-docs

# Demo (requires OPENAI_API_KEY)
pixi run openai-solar-demo <api_key>

# Build wheels (Python)
pixi run -e pbuild build-wheels
```
Playwright binaries must be installed once per environment: `pixi run playwright install` (or rely on Dockerfile which does this). For production container, the entrypoint sets up environment; `run.sh` expects `JURISDICTIONS` and `COMPASS_CONFIG` env vars to render input files then run `compass process`.

To add a new dependency, use `pixi add <package>`; this updates `pyproject.toml` and the lockfile atomically.
Use `pixi add --feature python-dev <package>` to add a dependency that is only used for development (tests, linting, docs, etc.).

## 5. Coding Guidelines (Python)
- Follow the repository style guide: avoid type hints, keep numpy-style docstrings, prefer protected helpers until APIs stabilize, and mirror existing naming/visibility patterns.
- Follow Ruff configuration (79 char lines, 72 char lines for docstrings, double quotes, numpy docstyle). Run locally: `pixi run -e pdev ruff check .` and `pixi run -e pdev ruff format .` (Pixi includes ruff).
- Do not add comments unless they are absolutely critical to understanding; always prefer descriptive function and variable names instead.
- Use absolute imports under `compass.`.
- Logging: Use `logging.getLogger(__name__)`. Location-aware logging uses queue listener architecture (`utilities/logs.py`). For async tasks, ensure a `LocationFileLog` context per location when writing location-specific logs.
- Version: Never edit `_version.py` manually (auto-generated by `setuptools_scm`). Tag releases `vX.Y.Z`.
- Exceptions: Always raise specific custom exceptions from `compass.exceptions` (e.g., `COMPASSValueError`). Add new exceptions to this module if appropriate.
- Avoid blocking calls in async contexts without `await` or executor offloading.
- When adding extraction logic, mirror structure in existing solar/wind parsing modules (graphs.py, ordinance.py, parse.py) and supply validation counterparts.

### Function design

**Before writing code**, state what each function needs to accomplish and decide whether it coordinates a workflow or implements a step. Choose the [smallest change that meets the request](#keep-changes-proportional-to-the-request) (CMP009).

**As you write**, apply these standards to new and modified functions, including helpers:

- **Name the actual behavior (CMP001, CMP007).** Avoid `get` or `set` as the first word, even after leading underscores. Preserve required interface names. [Use a verb only when it adds meaning](#use-a-verb-only-when-it-adds-meaning). If a noun phrase tells callers what the function returns, prefer `website_crawl_keywords` over `get_website_keywords` or `resolve_website_keywords`.
- **Give each function one responsibility (CMP006).** Coordinating several steps toward one outcome is one responsibility. Separate tasks that change independently, such as parsing a response and saving it to disk.
- **Keep workflows at one level of abstraction (CMP003, CMP005).** If a search workflow pauses to normalize names and assemble several query strings, let `_website_search_queries(jurisdiction)` describe that step. Keep the related string operations together inside the helper.
- **Make decisions easy to read (CMP002, CMP004).** Keep control flow within three levels of nesting. Prefer guard clauses or `continue` over another nested branch. When several transformations obscure what an `if` tests, name the condition, for example `if _mentions_non_participation(text):`.
- **Avoid unnecessary helpers (CMP008).** Extract a step when its name makes the caller clearer than the inline code. Keep a simple expression inline if a wrapper would only repeat it. Neither function length nor helper count is the goal.
- **Use instance state directly (CMP010).** Don't pass an attribute back to a method on the same instance as a redundant parameter. Read it from `self` in the receiving method and keep any conditions there. Keep parameters for inputs that vary by call.
- **Arrange helpers for top-to-bottom reading.** Place module-level helpers after the public API and helper methods near the end of their class. Within each group, prefer the order in which calls first appear.

### Function design self-review

**Before finishing Python changes:**

1. Read each changed function and helper from top to bottom. Can you follow the steps and decisions without opening every definition? Apply the [YAGNI rule](#keep-changes-proportional-to-the-request) to the diff: remove anything justified only by a hypothetical future need.
2. Run `pixi run -e pdev lint-design <changed-python-files>` with the paths of the Python files you changed. Address findings introduced by your changes without refactoring unrelated code.
3. Apply the semantic checks yourself even when the static scan is clean. [LLM review](../docs/source/dev/function_design_review.rst) is optional, not a prerequisite for handoff.

## 6. Docstring Guidelines (Python)
- Use numpy-style docstrings to document classes, methods, and functions.
- Avoid type hints.
- Keep docstring length to 72 characters per line.
- Never include a period (".") at the end of the first line of docstrings.
- Do not add a short summary to __init__ methods. Instead, keep the line blank and start the "Parameters" section after a second newline.
- Do not document parameters in the class docstring - do that in the __init__ docstring instead.
- Do not add docstring to dunder methods (e.g., __str__, __repr__, etc.) unless absolutely necessary.
- All @property and @cached_property method documentation should be one line long and should start with the return type followed by a colon (e.g. `"""str: My string property"""`).
- If a parameter has a default value, always end the description with the sentence `"By default, <default value>."`
- If the default value for a parameter is **not** `None`, document it using the format: `param_name : type, default=<default value>`. If the default value for a parameter **is** `None`, use the format : `param_name : type, optional`.
- "Protected" functions and methods (i.e. starting with an underscore) should always be documented using **only** one-line summary docstrings.
- To exclude functions or classes from the public API documentation, start the docstring with the token ``[NOT PUBLIC API]``.

## 6a. Documentation Voice & Tutorials
- When drafting any tutorial, guide, or README-style content, write in a clear, professional instructional voice on the first pass. Avoid terse, fragmentary, tweet-like, or blog-like phrasing.
- Use complete sentences and smooth transitions that would fit a published tutorial. Prefer concise paragraphs over bullet lists unless the content is naturally a list of steps or signals.
- Highlight rationale and sequencing: describe what the reader should do, why it matters, and what to expect next. Keep tone consistent across the document to minimize later rewrites.

## 7. Coding Guidelines (Rust)
- Workspace-managed deps; update root `Cargo.toml` if adding shared dependency.
- Enforce `pixi run -e rdev cargo fmt --all --check` and `pixi run -e rdev cargo clippy -- -D warnings` locally before PR.
- Versioning: workspace version in root `Cargo.toml`; publish tags starting with `c` (CLI) or `d` (DB) trigger release jobs.

## 8. Testing Strategy
- Unit tests target granular modules (`tests/python/unit/...`). Add new tests adjacent to similar domain (e.g., new utility → `tests/python/unit/utilities/`).
- Integration tests at `tests/python/integration` cover full pipelines.
- Coverage thresholds enforced (`--cov-fail-under=30` for unit suite). Keep defensive code minimal; exclude per coverage config if necessary.
- All python test files (e.g. ``test_scenario.py``) should end with the following block of code:

  .. code-block:: python

      if __name__ == "__main__":
          pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])

  This allows the (single) file to be executed, running only the tests contained within, which is extremely useful when updating/modifying/adding tests in the file.
- Rust tests live in crate `src` using standard Cargo conventions; prefer small, deterministic tests.

## 9. Logging & Observability
- Queue-based logging ensures non-blocking writes; to add new structured exception logging, extend `_JsonExceptionFileHandler` or filters.
- Location-specific run logs + JSON exception summaries stored under analysis run directories.
- Use `COMPASS_DEBUG_LEVEL` env if needed for custom debug filtering (present pattern). Custom log levels defined: `TRACE=5`, `DEBUG_TO_FILE=9`.

## 10. Common Pitfalls & Gotchas
- Playwright version range pinned; mismatched versions can break stealth/c4ai features. Use Pixi lock or `--frozen` installation.
- Do not modify `_version.py` directly; tests or builds may assume dynamic version structure.
- Browser install required for crawl; forgetting `playwright install` causes runtime failures.
- Some services rely on external API keys (OpenAI, Anthropic); code should gracefully handle missing keys (check provider module patterns).

## 11. Implementing a Sample Feature (Reference Flow)
Example: Add a helper to print current package version.
1. Import `from compass import __version__`.
2. Provide CLI subcommand or simple script; place in `compass/scripts/` or extend `_cli/main.py`.
3. Write unit test in `tests/python/unit/` asserting semantic version pattern.
4. Run `pixi run -e pdev tests-u` → refine on failures.

## 12. CI/Release Lifecycle
- PR: Ruff lint → unit tests (locked + multi-OS) → integration tests. Fix lint first to avoid wasted CI cycles.
- Rust: check → fmt/clippy → tests.
- Docs must build with `--fail-on-warning`; ensure new references are valid.

## 13. Contribution & Style Extensions
- Follow Development Guidelines in `docs/source/dev/README.rst` for deeper details.
- Prefer pure helpers in `utilities/` for shared logic.
- Prefer simple dicts over dataclasses.
- Avoid complex inheritance unless mirroring existing pattern in `services/` or `extraction/`.

## 14. Quick Triage Guide for the Agent
- Need data extraction change? Inspect `extraction/<domain>/parse.py` and corresponding `validation/` modules.
- Need provider change (LLM/key mgmt)? See `services/openai.py`, `services/provider.py`.
- Need logging changes? `utilities/logs.py`.
- Need CLI behavior? `_cli/main.py` and `process.py`.

## 15. Security & Secrets
- Never commit API keys. Use environment variables (`OPENAI_API_KEY`, etc.).
- Review `Dockerfile` for production composition; builds wheels then copies source.

## Learnings

### Keep changes proportional to the request

**YAGNI (You Aren't Gonna Need It).** Before adding behavior, ask: **What part of the current request would fail without this?** If the only answer is that someone might need it later, leave it out. This applies to abstractions, extension points, configuration options, defensive checks, and fallbacks. If you suspect a bug, first reproduce it with a failing test, then make the smallest fix that makes the test pass.

**Do not add backward compatibility unless the user explicitly requests it.** When renaming an API, update its callers, tests, and documentation in the repository. Mention the breaking change at handoff rather than adding aliases, wrappers, or migration logic for hypothetical external callers. Don't write a test for an unrequested behavior and then use that test to justify the behavior.

Keep caller-specific behavior local. Before expanding a shared API or changing a shared policy, identify which requirement or failing test makes that necessary. Get approval before expanding the scope of the request.

For example, if a rate-limited provider spins when no jobs are running, yield in that branch; don't also redesign timeouts, cancellation, or shutdown for every service.

### Use a verb only when it adds meaning

When renaming a function, try dropping `get` or `set` before substituting another verb. If removing `resolve`, `replace`, or another verb loses no information, leave it out. Keep a verb when it tells callers about an action they need to know about: `fill_missing_keywords` fills gaps without replacing existing entries, and `_import_sibling_module` imports a module rather than linting it as `_lint_module` would suggest.
