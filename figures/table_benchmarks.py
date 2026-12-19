"""Table 3: rows bought and accuracy at price 2, Qwen3-4B against three benchmark policies.

Writes figures/latex/table_benchmarks.tex.
Accuracy is tie-averaged credit. Qwen3-4B: 200 games per circuit (gain and loss
wording pooled); benchmarks: 100 puzzles per circuit.
"""
from figures.data import ROOT, outcomes

POLICIES = [("Immediate MAP", "Immediate MAP"), ("Early stop", "Early stop"),
            ("Optimal", "Bayes-optimal DP"), ("Qwen3-4B", "Qwen3-4B"),
            ("Qwen3.5-9B", "Qwen3.5-9B direct"), ("Qwen3.5-9B thinking", "Qwen3.5-9B thinking B")]


def main():
    o = outcomes()
    o = o[o.cost == 2]
    lines = [r"\begin{table}[t]", r"\begin{center}",
             r"\caption{Mean rows bought and accuracy at two points per row. "
             r"Gain and loss are pooled. Per gate, benchmarks use 100 puzzles, Qwen3-4B plays 200 games, "
             r"and each Qwen3.5-9B mode plays 20.}",
             r"\label{tab:benchmarks}", r"\begin{tabular}{lcccc}", r"\hline",
             r" & \multicolumn{2}{c}{A AND B} & \multicolumn{2}{c}{(A AND B) OR C} \\",
             r"Policy & Rows & Correct & Rows & Correct \\", r"\hline"]
    for agent, label in POLICIES:
        cells = []
        for gate in ("and", "and_or"):
            g = o[(o.agent == agent) & (o.gate == gate)]
            cells += [f"{g.purchases.mean():.1f}", f"{g.credit.mean():.1%}".replace("%", r"\%")]
        row = " & ".join([label] + cells) + r" \\"
        if agent == "Qwen3-4B":
            lines.append(r"\hline")
        lines.append(row)
    lines += [r"\hline", r"\end{tabular}", r"\end{center}", r"\end{table}"]
    out = ROOT / "figures/latex/table_benchmarks.tex"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
