# Project instructions

- New Git branch names must not use the `codex/` prefix. Preserve existing branch names unless explicitly asked to rename them.
- Keep task generation independent of prices, rewards, wording, and participant IDs so matched-seed comparisons remain reproducible.
- Keep answers and unrevealed trials out of active-task API responses and model prompts.
- Record scoring and generation assumptions in README.md when changing the experiment.
- Validate environment changes with `python -m unittest discover -s tests -v`; validate browser JavaScript changes with `node --check vat/web/app.js`.
