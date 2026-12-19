"""Print and save (tables.md) the stopping and certainty tables from decisions.csv.

Usage, from this folder or the repository root:
    python3 summarize.py
Requires pandas.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = {"T1.0": "T = 1.0, presence 1.5", "A": "A: T = 0.6, presence 1.5", "B": "B: T = 0.6, presence 0"}
d = pd.read_csv(HERE / "decisions.csv")
d["certain"] = d.best_guess_probability >= 1 - 1e-9


def by_thinking():
    rows = []
    for run, label in RUNS.items():
        for capped in (False, True):
            part = d[(d.run == run) & (d.thinking_capped == capped)]
            g = part[part.is_guess]
            early = g[~g.certain]
            rows.append({
                "Run": label, "Thinking": "hit limit" if capped else "finished",
                "Decisions": len(part), "Buys / guesses": f"{int((~part.is_guess).sum())} / {len(g)}",
                "Planner agreement": f"{int(((part.action == 'buy') == (part.planner_action == 'buy')).sum())}/{len(part)}",
                "Guesses correct": f"{int(g.correct.sum())}/{len(g)}",
                "Purchases at guess, median (mean)": f"{g.purchases.median():g} ({g.purchases.mean():.1f})",
                "p* at guess, median (mean)": f"{g.best_guess_probability.median():.2f} ({g.best_guess_probability.mean():.2f})",
                "Guesses at p* = 1": f"{int(g.certain.sum())}/{len(g)}",
                "Correct with p* < 1": f"{int(early.correct.sum())}/{len(early)}",
                "Guesses where DP policy buys": f"{g.early_stop.mean():.0%}",
                "Median thinking tokens": f"{part.thinking_tokens.median():,.0f}"})
    return pd.DataFrame(rows)


def by_price():
    rows = []
    for run, label in RUNS.items():
        row = {"Run": label}
        for cost in sorted(d.cost.unique()):
            cells = []
            for capped in (False, True):
                g = d[(d.run == run) & (d.cost == cost) & d.is_guess & (d.thinking_capped == capped)]
                cells.append(f"{len(g)} · {g.purchases.median():g} · {g.best_guess_probability.median():.2f}"
                             if len(g) else "0")
            row[f"Price {cost}"] = " \\| ".join(cells)
        rows.append(row)
    return pd.DataFrame(rows)


tables = [("Decisions by whether thinking finished", by_thinking()),
          ("Guesses by price (finished \\| hit limit; guesses · median purchases · median p*)", by_price())]
def markdown(table):
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


text = "\n\n".join(f"### {title}\n\n{markdown(table)}" for title, table in tables) + "\n"
(HERE / "tables.md").write_text(text, encoding="utf-8", newline="\n")
print(text)
