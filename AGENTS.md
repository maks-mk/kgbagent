# Agent Instructions

## Project

This is a desktop AI agent built with Python 3.10+, a LangGraph runtime, and a PySide6 GUI. The application entry point is `main.py`; graph assembly and tool integration are in `agent.py`. The main source code is in `core/`, `tools/`, and `ui/`; tests are in `tests/`.

Before making changes, read the relevant sections of `README.md` and `docs/`. See `docs/PROJECT_STRUCTURE.md` for the module map, `docs/CONFIGURATION.md` for configuration, and `docs/SECURITY.md` for permissions and security boundaries. Follow any `AGENTS.md` files closer to the files being changed.

## Environment and Commands

The commands below are for Windows PowerShell. Use the Python interpreter from the project virtual environment.

- Create the environment: `python -m venv venv`
- Install dependencies: `venv\Scripts\pip.exe install -r requirements.txt`
- Create a local `.env` from the template when setting up for the first time: `Copy-Item env_example.txt .env`
- Run the application: `venv\Scripts\python.exe main.py`
- Run the full test suite: `venv\Scripts\python.exe -m pytest`
- Run selected tests: `venv\Scripts\python.exe -m pytest tests\test_<area>.py`
- Build the portable Windows application: `& .\build.bat`

The build uses the local `venv` and creates `dist/kgb.exe`. Do not build for routine changes unless a build is needed to verify the result. Do not assume a linter or formatter is configured: no project-wide configuration for either was found in the repository root.

## Changes and Verification

- Check `git status` and inspect existing changes before editing. Preserve user changes and avoid overwriting them unnecessarily.
- Keep changes focused in the relevant module and follow the surrounding code style.
- After changing code, run relevant tests. For changes with broad impact, run the full pytest suite. If tests or a build are unavailable or were not run, state that in the final summary.
- Review the diff for unrelated changes after editing. Use `git diff --check` to check patch whitespace.
- When behavior changes, update or add coverage in the relevant tests where appropriate.

## Configuration and Data

- Do not expose or commit secrets from `.env`, `.agent_state/`, local profiles, logs, or private HTTP headers.
- `.agent_state/` contains local state, profiles, and checkpoints. `logs/`, `.pytest_cache/`, `.tmp_tests/`, `venv/`, and `dist/` contain local, temporary, or generated data. Do not edit or delete these as part of routine tasks unless explicitly required.
- Make changes to example configuration in `env_example.txt`; do not use the real `.env` as a documentation template.
- Respect workspace boundaries and the existing approval flow for file operations, shell commands, and process launches.
