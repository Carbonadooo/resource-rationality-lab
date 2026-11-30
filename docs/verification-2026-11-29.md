# Verification — November 29, 2026

Historical verification of the initial prototype. Variable price modes described below were subsequently removed; the current task has one fixed price per trial.

Environment: Windows, Python 3.12, Node 24, Chrome. Local HTTP server at `http://127.0.0.1:8766`.

## Automated checks

- `python -m unittest discover -s tests -v`: all 17 tests passed.
- `node --check vat/web/app.js`: passed.
- HTTP integration tests cover JSON/CSV export responses, automatic JSON log persistence, evidence gating, and rejected mutations.

## Browser checks

| Scenario | Observed result |
| --- | --- |
| Default task | 4 of 40 observations visible at opening |
| Fixed price purchase | One additional row; spend 2.00 points; next price 2.00 |
| Guaranteed payoff after purchase | 25.00 payoff minus 2.00 cost = 23.00 net points |
| Custom prices 0, 1.25, 3, 8 | Two purchases reveal two rows; spend 1.25; next price 3.00 |
| Investment wording | Purchase wording changes with the same seeded evidence |
| Invalid model action: duplicate variable indices | Error shown; game remains active |
| Valid model action: submit V1 and V5 | Correct pair; 100.00 payoff minus 1.25 costs = 98.75 net points |
| Completed record | Result displays evidence ambiguity and terminal score |
| Browser file download | Chrome navigation to the attachment endpoint was blocked with `ERR_BLOCKED_BY_CLIENT`; successful browser download was not verified |

The export endpoints pass HTTP tests and completed records are saved automatically in `logs/`. Browser download restrictions were not bypassed.

The previously open page showed `Failed to fetch` while its local server was no longer running. The server was restarted. `start-local.ps1` provides an optional hidden background launch so a foreground terminal does not have to remain open. Active games are still memory-only and will be lost when the server is stopped or the computer restarts.

The repository was renamed to `resource-rationality-lab`. These checks validate software behavior, not model resource rationality or a Bayesian optimal policy.
