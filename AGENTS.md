# Project instructions

- New Git branch names must not use the `codex/` prefix. Preserve existing branch names unless explicitly asked to rename them.
- Never run `git commit`, `git merge`, `git rebase`, `git push` or any other command that creates commits or changes history unless the user explicitly asks for that step. Stage changes and propose a commit message instead.
- Keep task generation independent of prices, rewards, wording, and participant IDs so matched-seed comparisons remain reproducible.
- Keep answers and unrevealed trials out of active-task API responses and model prompts.
- Record scoring and generation assumptions in README.md when changing the experiment.
- Validate environment changes with `python -m unittest discover -s tests -v`; validate browser JavaScript changes with `node --check vat/web/app.js`.
