#!/usr/bin/env python3
"""
paired_overlap.py - paired comparison of MINENC against each baseline on the 455 common
instances, split by overlap (replaces the Welch tests in the overlapping-zone analysis).

For each subset (overlapping, non-overlapping, all) and each baseline:
  - MAE, bias, SD, RMSE per method (reproduces Table 7)
  - paired difference in absolute error (baseline - MINENC) and in signed error,
    with Wilcoxon signed-rank p and a 95% CI from a plate-level cluster bootstrap
    (whole images resampled, 10,000 draws, seed 1)
Also: MINENC's bias shift between overlapping and non-overlapping instances
(different instances, so an independent comparison), with Welch's t and a plate-level
cluster-bootstrap CI.
"""
import re, sys
import numpy as np, pandas as pd
from scipy import stats

common_f, files = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
c = pd.read_csv(common_f)
flag_col = [x for x in c.columns if x.startswith("Unnamed") or x == ""][0]
c["Overlap"] = c[flag_col].fillna(0).astype(int).eq(1)
c = c[["UID", "Actual_Diameter", "Overlap"]]
c["Image"] = c.UID.str.split("_").str[0].map(lambda s: re.search(r"\d+(?:\.\d+)+", s).group(0))
for name, f in files.items():
    d = pd.read_csv(f)[["UID", "Measured_Diameter"]].rename(columns={"Measured_Diameter": name})
    c = c.merge(d, on="UID", how="left")
missing = c[list(files)].isna().sum()
print("rows", len(c), "overlapping", c.Overlap.sum(), "missing per method", missing.to_dict())
for n in files:
    c[n + "_err"] = c[n] - c.Actual_Diameter

rng = np.random.default_rng(1)
B = 10000


def cluster_boot(df, fn):
    imgs = df.Image.unique()
    groups = {i: g for i, g in df.groupby("Image")}
    out = np.empty(B)
    for b in range(B):
        pick = rng.choice(imgs, len(imgs), replace=True)
        out[b] = fn(pd.concat([groups[i] for i in pick]))
    return np.percentile(out, [2.5, 97.5])


ref = "MINENC"
rows, comp = [], []
for label, sub in (("Non-overlapping", c[~c.Overlap]), ("Overlapping", c[c.Overlap]), ("All", c)):
    for n in files:
        e = sub[n + "_err"]
        rows.append(dict(Subset=label, Method=n, N=len(e), MAE=e.abs().mean(), Bias=e.mean(),
                         SD=e.std(ddof=1), RMSE=np.sqrt((e ** 2).mean())))
    for n in files:
        if n == ref:
            continue
        da = sub[n + "_err"].abs() - sub[ref + "_err"].abs()
        ds = sub[n + "_err"] - sub[ref + "_err"]
        lo_a, hi_a = cluster_boot(sub, lambda s: (s[n + "_err"].abs() - s[ref + "_err"].abs()).mean())
        lo_s, hi_s = cluster_boot(sub, lambda s: (s[n + "_err"] - s[ref + "_err"]).mean())
        comp.append(dict(Subset=label, Baseline=n, N=len(sub), Images=sub.Image.nunique(),
                         **{"MAE diff (baseline-MINENC)": da.mean(), "MAE diff 95% CI": f"{lo_a:.2f} to {hi_a:.2f}",
                            "Wilcoxon p (|error|)": stats.wilcoxon(sub[n + "_err"].abs(), sub[ref + "_err"].abs()).pvalue,
                            "MINENC closer (n)": int((da > 0).sum()),
                            "Signed diff (baseline-MINENC)": ds.mean(), "Signed diff 95% CI": f"{lo_s:.2f} to {hi_s:.2f}",
                            "Wilcoxon p (signed)": stats.wilcoxon(sub[n + "_err"], sub[ref + "_err"]).pvalue}))

t7 = pd.DataFrame(rows)
cp = pd.DataFrame(comp)
# bias shift of MINENC: overlapping vs non-overlapping (independent instances)
o, nn = c[c.Overlap][ref + "_err"], c[~c.Overlap][ref + "_err"]
w = stats.ttest_ind(o, nn, equal_var=False)
lo, hi = cluster_boot(c, lambda s: s[s.Overlap][ref + "_err"].mean() - s[~s.Overlap][ref + "_err"].mean())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(t7.round(4).to_string(index=False))
print(cp.round(4).to_string(index=False))
print(f"MINENC bias shift overlapping - non-overlapping: {o.mean()-nn.mean():+.3f} mm, Welch t={w.statistic:.2f} p={w.pvalue:.2e}, plate-bootstrap 95% CI {lo:.2f} to {hi:.2f}")
with pd.ExcelWriter("paired_overlap_results.xlsx") as x:
    t7.to_excel(x, sheet_name="Table 7 check", index=False)
    cp.to_excel(x, sheet_name="Paired vs MINENC", index=False)
