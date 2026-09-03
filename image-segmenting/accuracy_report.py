"""
accuracy_report.py -- percentage-accuracy report for the a* tier classifier.

Computes and reports THREE different accuracy numbers, because they answer
different questions -- pick the one that matches the claim you're making:

  1. Overall 3-class accuracy (negative / low / high) -- in-sample AND
     leave-one-out cross-validated (the honest, out-of-sample estimate).
  2. Binary accuracy: any target present (low+high pooled) vs. negative.
  3. Pairwise accuracy: low vs. negative specifically (the hardest, most
     clinically informative boundary), and high vs. negative.

Also reports per-group means/SDs and significance tests (t-test, ANOVA) so
the accuracy numbers have their statistical context alongside them.

Usage:
    python3 accuracy_report.py measurements.csv concentrations.csv [outdir]

Input files: standard pipeline output.
    measurements.csv     -- must contain 'image' and 'a' columns
    concentrations.csv   -- must contain 'image' and 'concentration_molar'
                            (0 = negative, >=1e-7 = high, else = low)
"""
import sys
import os
import numpy as np
import pandas as pd
from scipy import stats

HIGH_THRESH = 1e-7   # molar >= this -> "high" tier


def best_threshold_acc(x, y):
    """Best single-threshold balanced accuracy for a binary split. Returns
    (accuracy, threshold, direction)."""
    x = np.asarray(x); y = np.asarray(y)
    if len(np.unique(y)) < 2 or len(np.unique(x)) < 2:
        return 0.5, None, "greater"
    cand = np.unique(x)
    ths = np.concatenate([[cand.min() - 1], (cand[:-1] + cand[1:]) / 2, [cand.max() + 1]])
    best = (0.0, None, "greater")
    for th in ths:
        for d in ("greater", "less"):
            pred = x >= th if d == "greater" else x <= th
            acc = np.mean(pred == (y == 1))
            if acc > best[0]:
                best = (acc, th, d)
    return best


def best_two_threshold_3class_acc(x, tier):
    """Best pair of thresholds splitting x into negative/low/high, maximizing
    overall 3-class accuracy. Returns (accuracy, t_low, t_high)."""
    cand = np.unique(x)
    if len(cand) < 3:
        return 0.0, None, None
    mids = (cand[:-1] + cand[1:]) / 2
    best = (0.0, None, None)
    for t1 in mids:
        for t2 in mids:
            if t2 <= t1:
                continue
            pred = np.where(x < t1, "negative", np.where(x >= t2, "high", "low"))
            acc = np.mean(pred == tier)
            if acc > best[0]:
                best = (acc, t1, t2)
    return best


def loo_3class_acc(x, tier):
    """Leave-one-out cross-validated 3-class accuracy: refit the two
    thresholds on all-but-one, predict the held-out point, repeat."""
    n = len(x)
    correct = 0
    for i in range(n):
        x_tr = np.delete(x, i); tier_tr = np.delete(tier, i)
        acc, t1, t2 = best_two_threshold_3class_acc(x_tr, tier_tr)
        if t1 is None:
            continue
        pred_i = "negative" if x[i] < t1 else ("high" if x[i] >= t2 else "low")
        correct += int(pred_i == tier[i])
    return correct / n


def loo_binary_acc(x, y):
    """Leave-one-out cross-validated binary accuracy."""
    n = len(x)
    correct = 0
    for i in range(n):
        x_tr = np.delete(x, i); y_tr = np.delete(y, i)
        acc, th, d = best_threshold_acc(x_tr, y_tr)
        if th is None:
            continue
        pred_i = (x[i] >= th) if d == "greater" else (x[i] <= th)
        correct += int(pred_i == (y[i] == 1))
    return correct / n


def cohend(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else float("nan")


def rgb_to_a_star(R, G, B):
    """sRGB (0-255) -> CIE Lab a* (D65 white point). Vectorised over arrays."""
    R, G, B = np.asarray(R, float), np.asarray(G, float), np.asarray(B, float)

    def f(t):
        return np.where(t > 0.04045, ((t + 0.055) / 1.055) ** 2.4, t / 12.92)

    r, g, b = f(R / 255), f(G / 255), f(B / 255)
    X = r * 0.4124 + g * 0.3576 + b * 0.1805
    Y = r * 0.2126 + g * 0.7152 + b * 0.0722
    Z = r * 0.0193 + g * 0.1192 + b * 0.9505
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883

    def fx(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)

    return 500 * (fx(X / Xn) - fx(Y / Yn))


def compute_normalized_a(df):
    """Background-normalized a*: divide tube RGB by that image's background RGB,
    rescale to mid-gray (128), then recompute a* from the normalized RGB.
    Requires R,G,B and bg_R,bg_G,bg_B columns."""
    needed = ["R", "G", "B", "bg_R", "bg_G", "bg_B"]
    if not all(c in df.columns for c in needed):
        return None
    sub = df.dropna(subset=needed)
    if len(sub) == 0:
        return None
    nR = (sub["R"] / sub["bg_R"] * 128).clip(0, 255)
    nG = (sub["G"] / sub["bg_G"] * 128).clip(0, 255)
    nB = (sub["B"] / sub["bg_B"] * 128).clip(0, 255)
    a_norm = rgb_to_a_star(nR, nG, nB)
    return sub.index, np.asarray(a_norm)


def main(mcsv, ccsv, outdir="."):
    os.makedirs(outdir, exist_ok=True)
    m = pd.read_csv(mcsv); c = pd.read_csv(ccsv)
    m["key"] = m["image"].astype(str).str.strip()
    c["key"] = c["image"].astype(str).str.strip()
    df = m.merge(c[["key", "concentration_molar"]], on="key", how="inner")
    df["molar"] = pd.to_numeric(df["concentration_molar"], errors="coerce")
    df = df.dropna(subset=["molar", "a"])
    if len(df) == 0:
        print("No matched rows between measurements and concentrations. "
             "Check that 'image' values line up between the two files.")
        sys.exit(1)

    df["tier"] = np.where(df.molar == 0, "negative",
                 np.where(df.molar >= HIGH_THRESH, "high", "low"))

def run_report(a, tier, label, out):
    """Runs the full accuracy report on one a* array + tier labels. `label`
    is a short tag ("RAW" or "NORMALIZED") printed in the section header.
    Returns a dict of the headline numbers for the before/after summary."""
    headline = {}

    out("\n" + "-" * 70)
    out(f"1. OVERALL 3-CLASS ACCURACY (negative / low / high)  [{label}]")
    out("-" * 70)
    if len(set(tier)) == 3:
        acc3, t1, t2 = best_two_threshold_3class_acc(a, tier)
        out(f"  In-sample accuracy      : {acc3:.1%}   (thresholds: a*<{t1:.2f}=negative, "
            f"{t1:.2f}<=a*<{t2:.2f}=low, a*>={t2:.2f}=high)")
        loo3 = loo_3class_acc(a, tier)
        out(f"  Leave-one-out accuracy  : {loo3:.1%}   <- honest out-of-sample estimate")
        headline["3class_loo"] = loo3
    else:
        out("  Skipped: need all three tiers (negative/low/high) present.")

    out("\n" + "-" * 70)
    out(f"2. BINARY ACCURACY (any target [low+high] vs. negative)  [{label}]")
    out("-" * 70)
    y_bin = (tier != "negative").astype(int)
    if len(set(y_bin)) == 2:
        accb, thb, db = best_threshold_acc(a, y_bin)
        out(f"  In-sample accuracy      : {accb:.1%}   (a* {'>=' if db=='greater' else '<='} {thb:.2f} -> positive)")
        loob = loo_binary_acc(a, y_bin)
        out(f"  Leave-one-out accuracy  : {loob:.1%}   <- honest out-of-sample estimate")
        headline["binary_loo"] = loob
    else:
        out("  Skipped: need both classes present.")

    out("\n" + "-" * 70)
    out(f"3. PAIRWISE ACCURACY (hardest / most clinically relevant boundaries)  [{label}]")
    out("-" * 70)
    for pair in [("low", "negative"), ("high", "negative"), ("high", "low")]:
        g1v = a[tier == pair[0]]; g2v = a[tier == pair[1]]
        if len(g1v) < 2 or len(g2v) < 2:
            out(f"  {pair[0]} vs {pair[1]:10}: skipped (need >=2 per group)")
            continue
        x_pair = np.concatenate([g1v, g2v])
        y_pair = np.concatenate([np.ones(len(g1v)), np.zeros(len(g2v))])
        accp, thp, dp = best_threshold_acc(x_pair, y_pair)
        loop = loo_binary_acc(x_pair, y_pair)
        t, p = stats.ttest_ind(g1v, g2v, equal_var=False)
        d = cohend(g1v, g2v)
        out(f"  {pair[0]:>8} vs {pair[1]:<8}: single-sample acc={accp:.1%}  "
            f"LOO acc={loop:.1%}  |  Welch p={p:.2e}  Cohen's d={d:.2f}")
        if pair == ("low", "negative"):
            headline["low_vs_neg_loo"] = loop

    if len(set(tier)) == 3:
        groups = [a[tier == t] for t in ["negative", "low", "high"]]
        f, pf = stats.f_oneway(*groups)
        out(f"\nOne-way ANOVA across all 3 tiers [{label}]: F={f:.1f}  p={pf:.2e}")

    return headline


def main(mcsv, ccsv, outdir="."):
    os.makedirs(outdir, exist_ok=True)
    m = pd.read_csv(mcsv); c = pd.read_csv(ccsv)
    m["key"] = m["image"].astype(str).str.strip()
    c["key"] = c["image"].astype(str).str.strip()
    df = m.merge(c[["key", "concentration_molar"]], on="key", how="inner")
    df["molar"] = pd.to_numeric(df["concentration_molar"], errors="coerce")
    df = df.dropna(subset=["molar", "a"])
    if len(df) == 0:
        print("No matched rows between measurements and concentrations. "
             "Check that 'image' values line up between the two files.")
        sys.exit(1)

    df["tier"] = np.where(df.molar == 0, "negative",
                 np.where(df.molar >= HIGH_THRESH, "high", "low"))

    lines = []

    def out(s):
        print(s)
        lines.append(s)

    out("=" * 70)
    out("ACCURACY REPORT: RAW vs. BACKGROUND-NORMALIZED a*")
    out("=" * 70)
    n_by_tier = {t: int((df["tier"] == t).sum()) for t in ["negative", "low", "high"]}
    out(f"\nMatched {len(df)} tube(s): {n_by_tier}\n")
    for t in ["negative", "low", "high"]:
        vals = df.loc[df.tier == t, "a"].values
        if len(vals):
            out(f"  {t:10} n={len(vals):3}  a* mean={vals.mean():+7.3f}  sd={vals.std(ddof=1):6.3f}")

    # ---- RAW report ---------------------------------------------------
    a_raw = df["a"].values
    tier_raw = df["tier"].values
    head_raw = run_report(a_raw, tier_raw, "RAW", out)

    # ---- NORMALIZED report ---------------------------------------------
    norm_result = compute_normalized_a(df)
    head_norm = {}
    if norm_result is None:
        out("\n" + "=" * 70)
        out("NORMALIZED report skipped: measurements.csv is missing R,G,B or "
           "bg_R,bg_G,bg_B columns. Re-run the batch with the current "
           "run_sam_analysis.py / run_from_folders.py, which log these.")
        out("=" * 70)
    else:
        idx, a_norm = norm_result
        tier_norm = df.loc[idx, "tier"].values
        out("\n" + "#" * 70)
        out("NORMALIZED a* (tube RGB / background RGB, rescaled)")
        out("#" * 70)
        for t in ["negative", "low", "high"]:
            vals = a_norm[tier_norm == t]
            if len(vals):
                out(f"  {t:10} n={len(vals):3}  a* mean={vals.mean():+7.3f}  sd={vals.std(ddof=1):6.3f}")
        head_norm = run_report(a_norm, tier_norm, "NORMALIZED", out)

    # ---- before/after summary -------------------------------------------
    out("\n" + "=" * 70)
    out("BEFORE vs AFTER NORMALIZATION -- SUMMARY")
    out("=" * 70)
    for key, desc in [("3class_loo", "3-class LOO accuracy"),
                      ("binary_loo", "binary LOO accuracy"),
                      ("low_vs_neg_loo", "low-vs-negative LOO accuracy")]:
        if key in head_raw and key in head_norm:
            delta = head_norm[key] - head_raw[key]
            out(f"  {desc:32}: raw={head_raw[key]:.1%}  normalized={head_norm[key]:.1%}  "
               f"({'+' if delta>=0 else ''}{delta:.1%})")
    out("=" * 70)

    out("\nNOTE: 'In-sample' accuracy is optimistic (threshold fit and scored on")
    out("the same data). 'Leave-one-out' accuracy is the honest, defensible")
    out("number for a poster/paper -- report that one as your headline figure.")

    report_path = os.path.join(outdir, "accuracy_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    mcsv = sys.argv[1]
    ccsv = sys.argv[2]
    outdir = sys.argv[3] if len(sys.argv) > 3 else "."
    main(mcsv, ccsv, outdir)