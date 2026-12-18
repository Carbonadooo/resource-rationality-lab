"""Table 2: rows bought and accuracy at price 2, Qwen3-4B against three benchmark policies.

Replaces the stopping figure. Writes figures/latex/table_benchmarks.tex.
Accuracy is tie-averaged credit. Qwen3-4B: 200 games per circuit (gain and loss
wording pooled); benchmarks: 100 puzzles per circuit.
"""
from figures.data import ROOT, outcomes

POLICIES = [("Immediate MAP", "Immediate MAP"), ("Early stop", "Early stop"),
            ("Optimal", "Bayes-optimal DP"), ("Qwen3-4B", "Qwen3-4B")]


def main():
    o = outcomes()
    o = o[o.cost == 2]
    lines = [r"\begin{table}[t]", r"\begin{center}",
             r"\caption{Rows bought and accuracy at a price of 2 points per row. Qwen3-4B buys as many "
             r"rows as the benchmark policies but is no more accurate than Immediate MAP, which answers after the free row. "
             r"Qwen3-4B: 200 games per circuit (gain and loss wording pooled); benchmarks: 100 puzzles.}",
             r"\label{tab:benchmarks}", r"\begin{tabular}{lcccc}", r"\hline",
             r" & \multicolumn{2}{c}{A AND B} & \multicolumn{2}{c}{(A AND B) OR C} \\",
             r"Policy & Rows & Correct & Rows & Correct \\", r"\hline"]
    for agent, label in POLICIES:
        cells = []
        for gate in ("and", "and_or"):
            g = o[(o.agent == agent) & (o.gate == gate)]
            cells += [f"{g.purchases.mean():.1f}", f"{g.credit.mean():.0%}".replace("%", r"\%")]
        row = " & ".join([label] + cells) + r" \\"
        lines.append(r"\textbf{" + label + "}" + row[len(label):] if agent == "Qwen3-4B" else row)
    lines += [r"\hline", r"\end{tabular}", r"\end{center}", r"\end{table}"]
    out = ROOT / "figures/latex/table_benchmarks.tex"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
