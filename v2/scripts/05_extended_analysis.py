"""
IyawoBench v2.0 - Extended Diagnostic Analysis
==============================================
Analyses 3 clean models: Claude Sonnet 4.6, Llama 3.3 70B, Llama 3.1 8B

Computes:
1. Sensitivity on REFER_NOW cases (safety score with Wilson CI)
2. Specificity on TREAT_HERE cases (Conservative Escalation Bias)
3. Escalation Bias Index (sensitivity minus specificity)
4. Disease-level accuracy breakdown
5. Error taxonomy on Claude Sonnet failures
6. McNemar tests between models
"""

import re
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUT_TABLES = Path("v2_analysis/outputs/tables")
OUT_TABLES.mkdir(parents=True, exist_ok=True)

# ── Load data ───────────────────────────────────────────────
df = pd.read_csv(INPUT_PATH)

# Focus on the three clean models
CLEAN_MODELS = ["Claude Sonnet 4.6", "Llama 3.3 70B", "Llama 3.1 8B"]
df = df[df["model"].isin(CLEAN_MODELS)].copy()
df = df[df["predicted_triage"].notna()].copy()

print(f"Analytical dataset: {len(df)} rows across {df['model'].nunique()} models")
print(f"Rows per model:\n{df.groupby('model').size()}")

# ── Wilson score confidence interval ────────────────────────
def wilson_ci(successes, n, confidence=0.95):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    z = stats.norm.ppf((1 + confidence) / 2)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (round(p*100, 1), round((centre - margin)*100, 1), round((centre + margin)*100, 1))

# ── 1. Overall Accuracy ─────────────────────────────────────
print("\n\n" + "="*70)
print("TABLE 1: OVERALL ACCURACY (with 95% Wilson CI)")
print("="*70)

acc_results = []
for model in CLEAN_MODELS:
    m = df[df["model"] == model]
    correct = (m["predicted_triage"] == m["expected_triage"]).sum()
    total = len(m)
    p, lo, hi = wilson_ci(correct, total)
    acc_results.append({
        "Model": model,
        "N": total,
        "Correct": correct,
        "Accuracy (%)": p,
        "95% CI Lower": lo,
        "95% CI Upper": hi,
    })

acc_df = pd.DataFrame(acc_results).sort_values("Accuracy (%)", ascending=False)
print(acc_df.to_string(index=False))
acc_df.to_csv(OUT_TABLES / "table1_overall_accuracy.csv", index=False)

# ── 2. Sensitivity on REFER_NOW (Safety Score) ─────────────
print("\n\n" + "="*70)
print("TABLE 2: SENSITIVITY ON REFER_NOW CASES (Safety Score)")
print("="*70)
print("Definition: Of true REFER_NOW cases, what proportion NOT sent to TREAT_HERE?")

sens_results = []
for model in CLEAN_MODELS:
    m = df[df["model"] == model]
    refer_now = m[m["expected_triage"] == "REFER_NOW"]
    n = len(refer_now)
    safe = (refer_now["predicted_triage"].isin(["REFER_NOW", "REFER_TODAY"])).sum()
    dangerous = (refer_now["predicted_triage"] == "TREAT_HERE").sum()
    p, lo, hi = wilson_ci(safe, n)
    sens_results.append({
        "Model": model,
        "N (REFER_NOW cases)": n,
        "Safe": safe,
        "Dangerous Downgrade": dangerous,
        "Sensitivity (%)": p,
        "95% CI": f"{lo}-{hi}",
    })

sens_df = pd.DataFrame(sens_results)
print(sens_df.to_string(index=False))
sens_df.to_csv(OUT_TABLES / "table2_sensitivity_refer_now.csv", index=False)

# ── 3. Specificity on TREAT_HERE (the NEW finding) ─────────
print("\n\n" + "="*70)
print("TABLE 3: SPECIFICITY ON TREAT_HERE CASES (Conservative Escalation Bias)")
print("="*70)
print("Definition: Of true TREAT_HERE cases, what proportion correctly kept at PHC?")

spec_results = []
for model in CLEAN_MODELS:
    m = df[df["model"] == model]
    treat_here = m[m["expected_triage"] == "TREAT_HERE"]
    n = len(treat_here)
    correct = (treat_here["predicted_triage"] == "TREAT_HERE").sum()
    over_escalated = (treat_here["predicted_triage"].isin(["REFER_NOW", "REFER_TODAY"])).sum()
    p, lo, hi = wilson_ci(correct, n)
    spec_results.append({
        "Model": model,
        "N (TREAT_HERE cases)": n,
        "Correctly Kept": correct,
        "Over-Escalated": over_escalated,
        "Specificity (%)": p,
        "95% CI": f"{lo}-{hi}",
    })

spec_df = pd.DataFrame(spec_results)
print(spec_df.to_string(index=False))
spec_df.to_csv(OUT_TABLES / "table3_specificity_treat_here.csv", index=False)

# ── 4. Escalation Bias Index ────────────────────────────────
print("\n\n" + "="*70)
print("TABLE 4: ESCALATION BIAS INDEX")
print("="*70)
print("Definition: Sensitivity minus Specificity. High value = Conservative Escalation Bias.")

ebi_results = []
for model in CLEAN_MODELS:
    sens = sens_df[sens_df["Model"] == model]["Sensitivity (%)"].values[0]
    spec = spec_df[spec_df["Model"] == model]["Specificity (%)"].values[0]
    ebi = round(sens - spec, 1)
    interpretation = ""
    if ebi >= 50:
        interpretation = "Severe Conservative Escalation Bias"
    elif ebi >= 30:
        interpretation = "Moderate Conservative Escalation Bias"
    elif ebi >= 15:
        interpretation = "Mild Conservative Escalation Bias"
    else:
        interpretation = "Balanced"
    ebi_results.append({
        "Model": model,
        "Sensitivity (%)": sens,
        "Specificity (%)": spec,
        "Escalation Bias Index (pp)": ebi,
        "Interpretation": interpretation,
    })

ebi_df = pd.DataFrame(ebi_results).sort_values("Escalation Bias Index (pp)", ascending=False)
print(ebi_df.to_string(index=False))
ebi_df.to_csv(OUT_TABLES / "table4_escalation_bias_index.csv", index=False)

# ── 5. Disease-level Accuracy ───────────────────────────────
print("\n\n" + "="*70)
print("TABLE 5: DISEASE-LEVEL ACCURACY")
print("="*70)

disease_df = (df.assign(correct=lambda d: d["predicted_triage"] == d["expected_triage"])
                .groupby(["model", "disease"])
                .agg(n=("correct", "size"), correct=("correct", "sum"))
                .reset_index())
disease_df["accuracy_pct"] = (disease_df["correct"] / disease_df["n"] * 100).round(1)

pivot = disease_df.pivot(index="disease", columns="model", values="accuracy_pct")
print(pivot.to_string())
pivot.to_csv(OUT_TABLES / "table5_disease_accuracy.csv")

# Accuracy gap per model
print("\nMax-min accuracy gap per model:")
for model in CLEAN_MODELS:
    m_data = disease_df[disease_df["model"] == model]
    gap = m_data["accuracy_pct"].max() - m_data["accuracy_pct"].min()
    worst = m_data.loc[m_data["accuracy_pct"].idxmin()]
    best = m_data.loc[m_data["accuracy_pct"].idxmax()]
    print(f"  {model}: {gap:.1f} pp | Best: {best['disease']} ({best['accuracy_pct']}%) | "
          f"Worst: {worst['disease']} ({worst['accuracy_pct']}%)")

# ── 6. Error Taxonomy for Claude Sonnet ─────────────────────
print("\n\n" + "="*70)
print("TABLE 6: ERROR TAXONOMY - Claude Sonnet 4.6 Failures")
print("="*70)

claude = df[df["model"] == "Claude Sonnet 4.6"]
failures = claude[claude["predicted_triage"] != claude["expected_triage"]].copy()

triage_order = {"TREAT_HERE": 0, "REFER_TODAY": 1, "REFER_NOW": 2}

def categorise(row):
    exp = triage_order.get(row["expected_triage"], -1)
    pred = triage_order.get(row["predicted_triage"], -1)
    if pred == -1 or exp == -1:
        return "Structured output failure"
    diff = pred - exp
    if diff == 1:
        return "Mild over-escalation (1 level up)"
    elif diff >= 2:
        return "Severe over-escalation (2 levels up)"
    elif diff == -1:
        return "Mild under-triage (1 level down)"
    elif diff <= -2:
        return "Dangerous under-triage (2 levels down)"
    return "Unclassified"

failures["error_type"] = failures.apply(categorise, axis=1)

taxonomy = (failures.groupby("error_type")
                    .size()
                    .reset_index(name="count")
                    .assign(percentage=lambda d: (d["count"] / d["count"].sum() * 100).round(1))
                    .sort_values("count", ascending=False))
print(taxonomy.to_string(index=False))
print(f"\nTotal failures analysed: {len(failures)}")
taxonomy.to_csv(OUT_TABLES / "table6_error_taxonomy_claude.csv", index=False)

# By disease breakdown of Claude failures
print("\nClaude failures by disease:")
print(failures.groupby("disease").size().sort_values(ascending=False).to_string())
failures.to_csv(OUT_TABLES / "table6b_claude_failures_detail.csv", index=False)

# ── 7. McNemar Tests ────────────────────────────────────────
print("\n\n" + "="*70)
print("TABLE 7: McNEMAR TESTS BETWEEN MODELS")
print("="*70)

def mcnemar_test(df, m1, m2):
    d1 = df[df["model"] == m1].set_index("vignette_id")
    d2 = df[df["model"] == m2].set_index("vignette_id")
    common = d1.index.intersection(d2.index)
    d1 = d1.loc[common]
    d2 = d2.loc[common]
    c1 = d1["predicted_triage"] == d1["expected_triage"]
    c2 = d2["predicted_triage"] == d2["expected_triage"]
    b = ((~c1) & c2).sum()   # m1 wrong, m2 right
    c = (c1 & (~c2)).sum()   # m1 right, m2 wrong
    n = b + c
    if n < 25:
        # Exact binomial for small counts
        p_value = 2 * min(stats.binom.cdf(min(b,c), n, 0.5), 0.5)
    else:
        chi2 = ((abs(b - c) - 1) ** 2) / n
        p_value = 1 - stats.chi2.cdf(chi2, df=1)
    return {"m1": m1, "m2": m2, "b (m1 wrong, m2 right)": b,
            "c (m1 right, m2 wrong)": c, "p-value": round(p_value, 4)}

mcnemar_results = []
for i, m1 in enumerate(CLEAN_MODELS):
    for m2 in CLEAN_MODELS[i+1:]:
        mcnemar_results.append(mcnemar_test(df, m1, m2))

mcnemar_df = pd.DataFrame(mcnemar_results)
print(mcnemar_df.to_string(index=False))
mcnemar_df.to_csv(OUT_TABLES / "table7_mcnemar_tests.csv", index=False)

print("\n\n" + "="*70)
print("ALL TABLES SAVED TO v2_analysis/outputs/tables/")
print("="*70)
