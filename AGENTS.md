# Repository Guide

## Verification

- Install for development with `python -m pip install -e ".[dev]"`; the dev extra provides Ruff, `build`, and Twine, not pytest.
- Do not run the full unittest suite unless the user explicitly asks; it takes roughly three minutes. Default to Ruff plus affected test classes/methods.
- When full verification is requested, use this order: `ruff check .`, `ruff format --check .`, `python -m build`, then `python -m unittest discover -s tests -t . -v`.
- Keep `-t .` in unittest discovery. Tests use package-relative imports, so `python -m unittest discover -s tests` fails to import `test_app` and `test_api`.
- Run one test with `python -m unittest tests.test_app.RouterViewAppTests.test_live_filtering_and_status`.
- CI tests Python 3.9 through 3.15 on Linux, macOS, and Windows. Do not introduce syntax unavailable on 3.9; `Optional[...]` is intentionally retained by the Ruff configuration.
- Resolve paths on both sides of path assertions. macOS rewrites `/var` to `/private/var`, and Windows may expand 8.3 names such as `RUNNER~1`.

## Architecture

- `src/routerview/core.py` owns OpenRouter fetching, cache/state JSON, model parsing, filtering, sorting, and scoring. Keep non-UI behavior here.
- `src/routerview/app.py` is the Textual TUI. Model loading runs in a `@work(thread=True)` worker and returns to the UI through `call_from_thread`.
- `src/routerview/api.py` is the five-function public Python API exported by `src/routerview/__init__.py`; these selectors return OpenRouter `router_id` strings.
- `src/routerview/cli.py` is the console entrypoint for both `routerview` and `python -m routerview`.
- Cache and UI state share the platform cache directory. `--data-dir` or `ROUTERVIEW_DATA_DIR` overrides it; `--offline` requires a valid existing cache.
- The Models API request deliberately uses `output_modalities=text,image,audio,video` and omits `limit`/`offset`, which makes OpenRouter return the complete matching list. Do not reintroduce client-side modality exclusions.
- OpenRouter aliases/meta-routes and negative-priced OpenRouter routes are deliberately excluded in `is_excluded_record`; preserve this distinction from concrete models.
- `Model.is_free` means the normalized display name ends in `(free)`, case-insensitively; token prices do not classify Free Models. `model_matches` suppresses zero-blended-cost models without that suffix.
- Keep cache schema version `0` unless the user explicitly approves a bump. If the request contract changes during development, delete only `routerview_models.json`, not the sibling UI-state file.

## Textual UI

- In async UI tests, wait for `app.workers.wait_for_complete()` and then wait for reactive events before assertions. A zero-delay `pilot.pause()` has raced on Windows; use real `pilot.click()` interactions or explicit setup refreshes where the event itself is not under test. State saves are debounced by 0.5 seconds.
- `ROUTERVIEW_THEME` replaces the registered built-in theme under the existing `flexoki` name. Adjust semantic variables there rather than scattering raw colors through CSS.
- Extrema are selected from raw numbers, but highlighting compares formatted cell text so visually equal rounded values tie. Columns in `LOWER_IS_BETTER` treat minima as best; do not highlight when displayed best and worst are equal.
- Keep the header title row and footer shortcuts, but do not restore Textual's top-left or lower-right command-palette controls (`HeaderIcon` is hidden and `Footer(show_command_palette=False)` is intentional).
- The OpenRouter URL is intentionally plain `Static` text in the right side of the status row. Do not replace it with Textual `Link`; that browser-opening widget crashed in the target console. Build the URL from `router_id`, not `canonical_slug`.
- Filter-panel visibility is part of persisted UI state under `filters-visible`; actions that show or toggle it must schedule a state save.

## Repository And Release

- When changing the package version, synchronize `pyproject.toml`, `src/routerview/__init__.py`, and the HTTP `User-Agent` version in `ModelStore.fetch_json`.
- Do not edit generated `*.egg-info`, `build/`, or `dist/` contents.
- Do not run any Git command, initialize a repository, stage, commit, push, tag, or publish a release unless the user explicitly requests that exact operation.
- Publishing a GitHub release triggers `.github/workflows/release.yml`, which validates, builds, smoke-tests wheel/sdist, and publishes through the `release` environment using PyPI Trusted Publishing.
