#!/usr/bin/env python3
"""
eucast_ast.py - EUCAST susceptibility interpretation and AST agreement metrics
for the MINENC pipeline (Mask R-CNN + minimum enclosing circle).

What it does
  1. Reads one Word table per plate image (e.g. "Table_2.8.1..docx") with the
     columns   Abbreviation | Antibiotic | Inhibition zone (mm) |
               Interpretation (S/I/R) | Resistant (mm) | Susceptible (mm)
     The Resistant column holds the R breakpoint ("<16"), the Susceptible
     column the S breakpoint ("≥22"). Breakpoints are taken per image and per
     antibiotic exactly as written in each table.
  2. Joins each disk with the prediction file(s) (minenco.csv, minencno.csv ...)
     by image ID (e.g. 2.8.1) and disk code (e.g. CIP).
  3. Interprets both the reference (Actual_Diameter) and the predicted
     (Measured_Diameter) zone with the EUCAST rule
          d >= S  -> S      d < R  -> R      otherwise -> I
          (I = "susceptible, increased exposure")
  4. Reports, per prediction file:
       - categorical agreement (CA), minor (mE), major (ME), very major (VME) errors,
         with Wilson 95% confidence intervals and the 3x3 S/I/R confusion matrix
       - the same metrics by antibiotic and (optionally) by zone type
       - near-breakpoint analysis: disks whose reference zone lies within
         1.0 / 1.5 / 2.0 mm of a breakpoint versus those further away
       - tolerance analysis: share of disks within +-1 / 1.5 / 2 / 3 mm of the
         reference, and how many category errors come from deviations that small
       - data checks: reference value in the table vs Actual_Diameter, the lab's
         S/I/R vs the S/I/R recomputed from the breakpoints, unmatched disks

Error definitions (CLSI M52 / FDA AST device guidance)
  CA  = reference and prediction in the same category          (/ all disks)
  mE  = one of the two is I, the other S or R                  (/ all disks)
  ME  = reference S, prediction R  (false resistance)          (/ reference-S disks)
  VME = reference R, prediction S  (false susceptibility)      (/ reference-R disks)
  Commonly used acceptance targets: CA >= 90 %, ME <= 3 %, VME <= 1.5 %.

Usage
  python eucast_ast.py --tables "path/to/tables" --pred minenco.csv
  python eucast_ast.py --tables tables --pred minenco.csv --pred minencno.csv \
                       --types disk_annotations.csv --out ast_results

  --tables   folder with the Word tables (all *.docx inside are read)
  --pred     prediction CSV with UID, Actual_Diameter, Measured_Diameter
             (UID like "2.8.1.xlsx_CIP"); repeat for several files
  --types    optional: disk_annotations.csv from disk_marker.py, to split the
             results by Regular / Irregular / Overlapping
  --common   use only the disks present in every --pred file, so all methods are
             compared on the same disks (the N=455 head-to-head set). The file
             name (without .csv) is used as the method name in every table.

  Two runs for the paper:
    # 1) MINENC's own clinical performance, all disks it measured
    python eucast_ast.py --tables tables --pred minencno.csv --out ast_minenc
    # 2) head-to-head on the common disks, one CSV per method in the same format
    python eucast_ast.py --tables tables --pred MINENC.csv --pred YOLOv11m.csv \
        --pred MaskRCNN_noPP.csv --pred FasterRCNN.csv --pred Hough.csv \
        --common --out ast_head_to_head
  --out      output folder (default: ast_results)

Outputs (in --out)
  ast_summary.xlsx         one sheet per analysis, all prediction files side by side
  per_disk_<name>.csv      every matched disk with categories and error type
  ast_report.txt           the headline numbers as plain text

Requires: pandas, python-docx, openpyxl   (pip install pandas python-docx openpyxl)
"""

import argparse
import math
import re
import sys
from pathlib import Path

try:
    import pandas as pd
    import docx
except ImportError:
    sys.exit("Please install the requirements:  pip install pandas python-docx openpyxl")

NEAR_WINDOWS = (1.0, 1.5, 2.0)          # mm from a breakpoint
TOLERANCES = (1.0, 1.5, 2.0, 3.0)       # mm between prediction and reference
NO_ZONE_MM = 6.0                        # disk diameter = no inhibition zone
TARGETS = {"CA": ">= 90%", "ME": "<= 3%", "VME": "<= 1.5%"}


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def image_id(text):
    """'Table_2.8.1..docx', '2.8.1.xlsx', '2.8.1. original.jpg' -> '2.8.1'."""
    m = re.search(r"\d+(?:\.\d+)+", str(text))
    return m.group(0) if m else None


def number(text):
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(text))
    return float(m.group(0).replace(",", ".")) if m else None


def interpret(d, r_bp, s_bp):
    """EUCAST: S if d >= S, R if d < R, else I. None if no breakpoints."""
    if d is None or r_bp is None or s_bp is None or pd.isna(d):
        return None
    if d >= s_bp:
        return "S"
    if d < r_bp:
        return "R"
    return "I"


def error_type(ref, pred):
    if ref is None or pred is None:
        return None
    if ref == pred:
        return "CA"
    if ref == "S" and pred == "R":
        return "ME"
    if ref == "R" and pred == "S":
        return "VME"
    return "mE"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


def pct(k, n):
    return k / n * 100 if n else float("nan")


def fmt_rate(k, n):
    if not n:
        return "n/a (0 disks)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {pct(k, n):.1f}% (95% CI {lo:.1f}-{hi:.1f})"


# --------------------------------------------------------------------------- #
#  Reading the inputs
# --------------------------------------------------------------------------- #
HEADER_KEYS = {
    "code": ("abbrev",),
    "name": ("antibiotic",),
    "zone": ("zone", "inhibition"),
    "lab": ("interpret",),
    "r_bp": ("resist",),
    "s_bp": ("suscept",),
}


def read_table(path):
    """Return a list of dicts, one per antibiotic row, from one Word table."""
    document = docx.Document(path)
    rows = []
    for table in document.tables:
        if not table.rows:
            continue
        header = [c.text.strip().lower() for c in table.rows[0].cells]
        cols = {}
        for key, words in HEADER_KEYS.items():
            for i, h in enumerate(header):
                if any(w in h for w in words) and i not in cols.values():
                    cols[key] = i
                    break
        if not {"code", "zone", "r_bp", "s_bp"} <= cols.keys():
            continue
        for tr in table.rows[1:]:
            cells = [c.text.strip() for c in tr.cells]
            code = re.sub(r"\s+", "", cells[cols["code"]]).upper()
            if not code:
                continue
            rows.append({
                "Disk": code,
                "Antibiotic": cells[cols["name"]] if "name" in cols else "",
                "Table_Zone": number(cells[cols["zone"]]),
                "Lab_Interpretation": (cells[cols["lab"]].strip().upper()[:1]
                                       if "lab" in cols else ""),
                "R_bp": number(cells[cols["r_bp"]]),
                "S_bp": number(cells[cols["s_bp"]]),
            })
    return rows


def read_tables(folder):
    records, problems = [], []
    files = sorted(Path(folder).glob("*.docx"))
    files = [f for f in files if not f.name.startswith("~$")]       # Word lock files
    for f in files:
        img = image_id(f.stem)
        if not img:
            problems.append({"File": f.name, "Problem": "no image ID in the file name"})
            continue
        try:
            rows = read_table(f)
        except Exception as exc:
            problems.append({"File": f.name, "Problem": f"cannot read: {exc}"})
            continue
        if not rows:
            problems.append({"File": f.name, "Problem": "no table with the expected columns"})
        seen = set()
        for r in rows:
            if r["Disk"] in seen:
                problems.append({"File": f.name, "Problem": f"{r['Disk']} listed twice - "
                                                            "first row used"})
                continue
            seen.add(r["Disk"])
            r.update(Image=img, Table_File=f.name)
            records.append(r)
    return pd.DataFrame(records), pd.DataFrame(problems), len(files)


def read_predictions(path):
    df = pd.read_csv(path)
    need = {"UID", "Actual_Diameter", "Measured_Diameter"}
    if not need <= set(df.columns):
        sys.exit(f"{path} needs the columns {sorted(need)}")
    parts = df["UID"].astype(str).str.rsplit("_", n=1)
    df["Image"] = parts.str[0].map(image_id)
    df["Disk"] = parts.str[1].str.upper().str.strip()
    return df[["UID", "Image", "Disk", "Actual_Diameter", "Measured_Diameter"]]


def read_types(path):
    df = pd.read_csv(path)
    if not {"Image", "Disk", "Type"} <= set(df.columns):
        sys.exit(f"{path} needs the columns Image, Disk, Type")
    df = df.assign(Image=df["Image"].map(image_id), Disk=df["Disk"].str.upper().str.strip())
    return df.drop_duplicates(["Image", "Disk"])[["Image", "Disk", "Type"]]


# --------------------------------------------------------------------------- #
#  Analysis
# --------------------------------------------------------------------------- #
def build_per_disk(tables, pred, types):
    df = pred.merge(tables, on=["Image", "Disk"], how="inner")
    if types is not None:
        df = df.merge(types, on=["Image", "Disk"], how="left")
    df["Difference"] = df["Measured_Diameter"] - df["Actual_Diameter"]
    df["Abs_Error"] = df["Difference"].abs()
    df["Ref_Category"] = [interpret(d, r, s) for d, r, s in
                          zip(df["Actual_Diameter"], df["R_bp"], df["S_bp"])]
    df["Pred_Category"] = [interpret(d, r, s) for d, r, s in
                           zip(df["Measured_Diameter"], df["R_bp"], df["S_bp"])]
    df["Error"] = [error_type(a, b) for a, b in zip(df["Ref_Category"], df["Pred_Category"])]
    df["Distance_to_Breakpoint"] = [
        min(abs(d - r), abs(d - s)) if r is not None and s is not None and not pd.isna(r)
        and not pd.isna(s) else float("nan")
        for d, r, s in zip(df["Actual_Diameter"], df["R_bp"], df["S_bp"])]
    df["Table_vs_Actual_OK"] = (df["Table_Zone"] - df["Actual_Diameter"]).abs() <= 0.5
    df["Lab_vs_Ref_OK"] = (df["Lab_Interpretation"] == df["Ref_Category"]) | \
                          (df["Lab_Interpretation"] == "")
    return df


def metrics(df):
    """Categorical metrics for one group of disks (rows without a category are skipped)."""
    d = df[df["Error"].notna()]
    n = len(d)
    n_s, n_i, n_r = ((d["Ref_Category"] == c).sum() for c in "SIR")
    ca, me, mi, vme = ((d["Error"] == e).sum() for e in ("CA", "ME", "mE", "VME"))
    out = {
        "N": n, "Ref S": n_s, "Ref I": n_i, "Ref R": n_r,
        "CA": ca, "CA %": pct(ca, n),
        "CA 95% CI": "%.1f-%.1f" % wilson(ca, n) if n else "",
        "mE": mi, "mE %": pct(mi, n),
        "ME": me, "ME % (of ref S)": pct(me, n_s),
        "ME 95% CI": "%.1f-%.1f" % wilson(me, n_s) if n_s else "",
        "VME": vme, "VME % (of ref R)": pct(vme, n_r),
        "VME 95% CI": "%.1f-%.1f" % wilson(vme, n_r) if n_r else "",
        "MAE (mm)": d["Abs_Error"].mean() if n else float("nan"),
        "Bias (mm)": d["Difference"].mean() if n else float("nan"),
    }
    return out


def grouped(df, by):
    rows = []
    for key, g in df.groupby(by, dropna=False):
        rows.append({by: key, **metrics(g)})
    return pd.DataFrame(rows).sort_values("N", ascending=False)


def near_breakpoint(df):
    rows = []
    dist = df["Distance_to_Breakpoint"]
    for w in NEAR_WINDOWS:
        rows.append({"Reference zone": f"within {w:g} mm of a breakpoint",
                     **metrics(df[dist <= w])})
    for w in NEAR_WINDOWS:
        rows.append({"Reference zone": f"more than {w:g} mm from a breakpoint",
                     **metrics(df[dist > w])})
    rows.append({"Reference zone": "all disks", **metrics(df)})
    return pd.DataFrame(rows)


def tolerance(df):
    d = df[df["Error"].notna()]
    n = len(d)
    errors = d[d["Error"] != "CA"]
    rows = []
    for t in TOLERANCES:
        within = (d["Abs_Error"] <= t).sum()
        small_err = (errors["Abs_Error"] <= t).sum()
        rows.append({
            "Tolerance (mm)": t,
            "Disks within tolerance": within,
            "% within tolerance": pct(within, n),
            "95% CI": "%.1f-%.1f" % wilson(within, n) if n else "",
            "Category errors (all)": len(errors),
            "...of which |error| <= tolerance": small_err,
            "...of which ME/VME with |error| <= tolerance":
                (errors[errors["Error"].isin(["ME", "VME"])]["Abs_Error"] <= t).sum(),
            "CA counting these as agreement %": pct((d["Error"] == "CA").sum() + small_err, n),
        })
    return pd.DataFrame(rows)


def confusion(df):
    d = df[df["Error"].notna()]
    m = pd.crosstab(d["Ref_Category"], d["Pred_Category"]).reindex(
        index=list("SIR"), columns=list("SIR"), fill_value=0)
    m.index = [f"Reference {c}" for c in m.index]
    m.columns = [f"Predicted {c}" for c in m.columns]
    return m


# --------------------------------------------------------------------------- #
#  Output
# --------------------------------------------------------------------------- #
def report_text(name, df, unmatched_pred, unmatched_tab):
    m = metrics(df)
    d = df[df["Error"].notna()]
    n = len(d)
    lines = [f"=== {name} ===",
             f"Matched disks with breakpoints: {n}  "
             f"(reference S {m['Ref S']}, I {m['Ref I']}, R {m['Ref R']})",
             f"Prediction rows without a table:  {unmatched_pred}",
             f"Table rows without a prediction:  {unmatched_tab}",
             "",
             f"Categorical agreement (CA): {fmt_rate(m['CA'], n)}   target {TARGETS['CA']}",
             f"Minor errors (mE):          {fmt_rate(m['mE'], n)}",
             f"Major errors (ME):          {fmt_rate(m['ME'], m['Ref S'])}   "
             f"target {TARGETS['ME']}",
             f"Very major errors (VME):    {fmt_rate(m['VME'], m['Ref R'])}   "
             f"target {TARGETS['VME']}",
             f"MAE {m['MAE (mm)']:.2f} mm, bias {m['Bias (mm)']:+.2f} mm", ""]
    dist = df["Distance_to_Breakpoint"]
    for w in (1.5, 2.0):
        near, far = metrics(df[dist <= w]), metrics(df[dist > w])
        lines.append(f"Reference within {w:g} mm of a breakpoint: N={near['N']}, "
                     f"CA {near['CA %']:.1f}%  |  further away: N={far['N']}, "
                     f"CA {far['CA %']:.1f}%")
    errs = d[d["Error"] != "CA"]
    for t in (1.5, 2.0):
        lines.append(f"Within +-{t:g} mm of reference: {fmt_rate((d['Abs_Error'] <= t).sum(), n)}"
                     f"; category errors with |error| <= {t:g} mm: "
                     f"{(errs['Abs_Error'] <= t).sum()} of {len(errs)}")
    return "\n".join(lines) + "\n"


def autosize(writer):
    for ws in writer.book.worksheets:
        ws.freeze_panes = "A2"
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value, float):
                    c.number_format = "0.00"
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60)


def side_by_side(frames, key):
    """Stack per-file tables with a 'Prediction file' column in front."""
    out = []
    for name, f in frames.items():
        f = f.copy()
        f.insert(0, "Prediction file", name)
        out.append(f)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description="EUCAST interpretation and AST agreement metrics.")
    ap.add_argument("--tables", required=True, help="folder with the per-image Word tables")
    ap.add_argument("--pred", required=True, action="append",
                    help="prediction CSV (UID, Actual_Diameter, Measured_Diameter); repeatable")
    ap.add_argument("--types", help="optional disk_annotations.csv to split by zone type")
    ap.add_argument("--common", action="store_true",
                    help="use only disks present in EVERY prediction file (same set for all "
                         "methods, like the N=455 head-to-head comparison)")
    ap.add_argument("--out", default="ast_results", help="output folder")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables, problems, n_files = read_tables(args.tables)
    if tables.empty:
        sys.exit(f"No usable tables found in {args.tables}")
    types = read_types(args.types) if args.types else None
    print(f"Read {n_files} table file(s), {len(tables)} antibiotic rows, "
          f"{tables['Image'].nunique()} image(s).")

    preds = {}
    for p in args.pred:
        name = Path(p).stem
        if name in preds:
            sys.exit(f"Two prediction files are both called '{name}' - rename one.")
        preds[name] = read_predictions(p)
    if args.common:
        common = set.intersection(*(set(zip(d["Image"], d["Disk"])) for d in preds.values()))
        for name, d in preds.items():
            keep = [k in common for k in zip(d["Image"], d["Disk"])]
            print(f"{name}: {len(d)} disks -> {sum(keep)} common to all prediction files")
            preds[name] = d[keep]

    overview, conf, by_ab, by_type, near, tol, checks = {}, [], {}, {}, {}, {}, []
    unmatched_rows, report = [], []
    for name, pred in preds.items():
        df = build_per_disk(tables, pred, types)
        df.to_csv(out / f"per_disk_{name}.csv", index=False)

        keys_t = set(zip(tables["Image"], tables["Disk"]))
        keys_p = set(zip(pred["Image"], pred["Disk"]))
        pred_only = pred[[k not in keys_t for k in zip(pred["Image"], pred["Disk"])]]
        tab_only = tables[[k not in keys_p for k in zip(tables["Image"], tables["Disk"])]]
        imgs_with_tables = set(tables["Image"])
        for _, r in pred_only[pred_only["Image"].isin(imgs_with_tables)].iterrows():
            unmatched_rows.append({"Prediction file": name, "Side": "prediction only",
                                   "Image": r["Image"], "Disk": r["Disk"],
                                   "Reason": "no table row for this disk"})
        no_table = pred_only[~pred_only["Image"].isin(imgs_with_tables)]
        for img, g in no_table.groupby("Image"):
            unmatched_rows.append({"Prediction file": name, "Side": "prediction only",
                                   "Image": img, "Disk": f"{len(g)} disks",
                                   "Reason": "no table for this image yet"})
        for _, r in tab_only.iterrows():
            zone = r["Table_Zone"]
            unmatched_rows.append({"Prediction file": name, "Side": "table only",
                                   "Image": r["Image"], "Disk": r["Disk"],
                                   "Reason": "no zone (6 mm) - not in diameter evaluation"
                                   if zone is not None and zone <= NO_ZONE_MM
                                   else f"zone {zone:g} mm but no prediction"
                                   if zone is not None else "no zone value"})

        overview[name] = metrics(df)
        c = confusion(df).reset_index().rename(columns={"index": "Reference"})
        c.insert(0, "Prediction file", name)
        conf.append(c)
        by_ab[name] = grouped(df, "Disk")
        if types is not None:
            by_type[name] = grouped(df, "Type")
        near[name] = near_breakpoint(df)
        tol[name] = tolerance(df)
        bad = df[~df["Table_vs_Actual_OK"] | ~df["Lab_vs_Ref_OK"]]
        for _, r in bad.iterrows():
            checks.append({"Prediction file": name, "UID": r["UID"], "Disk": r["Disk"],
                           "Table zone": r["Table_Zone"], "Actual_Diameter": r["Actual_Diameter"],
                           "Lab S/I/R": r["Lab_Interpretation"],
                           "Recomputed S/I/R": r["Ref_Category"],
                           "R bp": r["R_bp"], "S bp": r["S_bp"],
                           "Issue": "; ".join(
                               (["table zone differs from Actual_Diameter"]
                                if not r["Table_vs_Actual_OK"] else []) +
                               (["lab S/I/R differs from breakpoint rule"]
                                if not r["Lab_vs_Ref_OK"] else []))})
        no_bp = df[df["Error"].isna()]
        for _, r in no_bp.iterrows():
            checks.append({"Prediction file": name, "UID": r["UID"], "Disk": r["Disk"],
                           "Issue": "missing breakpoint - excluded"})
        report.append(report_text(name, df, len(pred_only), len(tab_only)))

    ov = pd.DataFrame(overview).T.reset_index().rename(columns={"index": "Prediction file"})
    definitions = pd.DataFrame({
        "Term": ["S / I / R", "CA", "mE", "ME", "VME", "Targets", "Distance to breakpoint",
                 "Tolerance analysis"],
        "Meaning": [
            "EUCAST: S if zone >= S breakpoint, R if zone < R breakpoint, otherwise I "
            "(susceptible, increased exposure). Breakpoints taken from each image's table.",
            "Categorical agreement: same category for reference and prediction (/ all disks).",
            "Minor error: one category is I, the other S or R (/ all disks).",
            "Major error: reference S, prediction R - false resistance (/ reference-S disks).",
            "Very major error: reference R, prediction S - false susceptibility "
            "(/ reference-R disks).",
            "Commonly used acceptance criteria (CLSI M52, FDA AST device guidance): "
            "CA >= 90%, ME <= 3%, VME <= 1.5%.",
            "min(|reference - R breakpoint|, |reference - S breakpoint|) in mm.",
            "Share of disks whose prediction is within t mm of the reference, and how many "
            "category errors come from deviations no larger than t mm.",
        ]})
    with pd.ExcelWriter(out / "ast_summary.xlsx", engine="openpyxl") as w:
        ov.to_excel(w, sheet_name="Overview", index=False)
        pd.concat(conf, ignore_index=True).to_excel(w, sheet_name="Confusion SIR", index=False)
        side_by_side(near, "near").to_excel(w, sheet_name="Near breakpoint", index=False)
        side_by_side(tol, "tol").to_excel(w, sheet_name="Tolerance", index=False)
        side_by_side(by_ab, "ab").to_excel(w, sheet_name="By antibiotic", index=False)
        if by_type:
            side_by_side(by_type, "type").to_excel(w, sheet_name="By zone type", index=False)
        pd.DataFrame(checks or [{"Issue": "no issues found"}]).to_excel(
            w, sheet_name="Data checks", index=False)
        pd.DataFrame(unmatched_rows or [{"Reason": "everything matched"}]).to_excel(
            w, sheet_name="Unmatched", index=False)
        if not problems.empty:
            problems.to_excel(w, sheet_name="Table problems", index=False)
        definitions.to_excel(w, sheet_name="Definitions", index=False)
        autosize(w)

    text = "\n".join(report)
    (out / "ast_report.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Results written to {out.resolve()}")


if __name__ == "__main__":
    main()
