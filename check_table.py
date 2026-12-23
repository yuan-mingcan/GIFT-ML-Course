"""Recompute Table 1 relative retention from the published rounded averages."""
import csv
from pathlib import Path

# Ma et al., arXiv:2603.25072, Table 1. These are not model runs.
rows = [(4,53.5,58.7,85.6,93.9), (8,56.6,60.8,90.6,97.3),
        (16,58.4,62.0,93.4,99.2), (32,60.3,62.9,96.5,100.6)]
Path("results").mkdir(exist_ok=True)
with open("results/paper_check.csv","w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["budget","paper_uniform","paper_gift","relative_uniform_pct",
                "relative_gift_pct","absolute_gain_pp"])
    for k, baseline, gift, b_pct, g_pct in rows:
        ratios = [round(100*v/62.5,1) for v in (baseline,gift)]
        assert ratios == [b_pct,g_pct]
        w.writerow([k,baseline,gift,*ratios,round(gift-baseline,1)])
