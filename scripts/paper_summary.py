"""Usage: python -m scripts.paper_summary  (reads results/tables, prints the numbers the paper needs)"""

import pandas as pd
from math import comb

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
ORDER = ["nominal", "averaged", "safe", "milp", "nested", "coevo", "ga", "decoder"]
PAIRS = {("decoder", "ga"), ("decoder", "milp"), ("ga", "milp"), ("coevo", "nested"),
         ("decoder", "coevo"), ("decoder", "safe"), ("coevo", "safe")}

for name in ("main", "overlap"):
    t = pd.read_csv(f"results/tables/{name}_per_instance.csv")
    cols = [m for m in ORDER if m in set(t.method)]
    print(f"\n== {name}: median gap to best known value (%)")
    print((100 * t.pivot_table(index=["kind", "n"], columns="method", values="gap_best", aggfunc="median"))[cols].round(2))
    w = pd.read_csv(f"results/tables/{name}_wilcoxon.csv")
    w = w[[(r, o) in PAIRS for r, o in zip(w.reference, w.other)]]
    print(f"\n== {name}: paired Wilcoxon, wins/ties/losses of the reference, Holm-corrected p")
    print(w[["kind", "n", "reference", "other", "instances", "wins", "ties", "losses", "p_holm"]].round(4).to_string(index=False))

t = pd.read_csv("results/tables/main_per_instance.csv")
d = t[(t.method == "decoder") & t.bound.notna()]
print("\n== main: decoder gap to the MILP dual bound (%), median and instances with a bound")
print(d.groupby(["kind", "n"])["gap_bound"].agg(median=lambda s: round(100 * s.median(), 2), instances="count"))

o = pd.read_csv("results/tables/overlap_per_instance.csv")
o["space"] = ["small, C(K,G) <= 40" if comb(k, g) <= 40 else "large, C(K,G) > 40" for k, g in zip(o.K, o.gamma)]
cols = [m for m in ORDER if m in set(o.method)]
print("\n== overlap: median gap (%) by size of the adversary space")
print((100 * o.pivot_table(index=["space", "kind"], columns="method", values="gap_best", aggfunc="median"))[cols].round(2))

for name in ("main", "overlap"):
    p = pd.read_csv(f"results/tables/{name}_price_of_robustness.csv")
    p = p[p.method.isin(["nominal", "averaged", "decoder"])]
    print(f"\n== {name}: price of robustness by Γ/K (mean %), decoder vs nominal solution")
    print((100 * p[p.method == "decoder"].groupby(["kind", "budget_ratio"])[["cost_increase", "worst_reduction"]].mean()).round(2))
