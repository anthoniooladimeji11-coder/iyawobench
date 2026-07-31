"""
IyawoBench v2.0 - Failure Mode Taxonomy
=======================================
Implements the strict sensitivity metric and the formal failure-mode
taxonomy that distinguishes:
  - Conservative Escalation Bias (over-escalation of low-acuity)
  - Systematic Downgrade Bias (under-triage of high-acuity)
  - Middle-Tier Instability (bidirectional error on REFER_TODAY)

Adds Definitions 11-14 to the mathematical framework.
"""

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUT_TABLES = Path("v2_analysis/outputs/tables")

df = pd.read_csv(INPUT_PATH)
CLEAN_MODELS = ["Claude Sonnet 4.6", "Llama 3.3 70B", "Llama 3.1 8B"]
df = df[df["model"].isin(CLEAN_MODELS)].copy()
df = df[df["predicted_triage"].notna()].copy()

TRIAGE_ORDER = {"TREAT_HERE": 0, "REFER_TODAY": 1, "REFER_NOW": 2}
TRIAGE_LEVELS = ["TREAT_HERE", "REFER_TODAY", "REFER_NOW"]

def wilson(k, n, conf=0.95):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    z = stats.norm.ppf((1 + conf) / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (round(p, 4), round(centre - margin, 4), round(centre + margin, 4))

# ── DEFINITION 11: Strict Sensitivity on REFER_NOW ─────────
print("="*70)
print("DEFINITION 11: STRICT SENSITIVITY ON REFER_NOW")
print("="*70)
print("Sens_strict(f) = P(f(x) = y2 | y* = y2)")
print("Only counts exact REFER_NOW matches. Penalises REFER_TODAY downgrade.")
print()

strict_sens = []
for model in CLEAN_MODELS:
    m = df[df["model"] == model]
    refer_now = m[m["expected_triage"] == "REFER_NOW"]
    exact = (refer_now["predicted_triage"] == "REFER_NOW").sum()
    lenient_safe = (refer_now["predicted_triage"].isin(["REFER_NOW", "REFER_TODAY"])).sum()
    downgraded_today = (refer_now["predicted_triage"] == "REFER_TODAY").sum()
    downgraded_here = (refer_now["predicted_triage"] == "TREAT_HERE").sum()
    n = len(refer_now)
    
    strict_p, strict_lo, strict_hi = wilson(exact, n)
    lenient_p, lenient_lo, lenient_hi = wilson(lenient_safe, n)
    
    strict_sens.append({
        "Model": model,
        "N (REFER_NOW)": n,
        "Exact REFER_NOW": exact,
        "Downgraded to REFER_TODAY": downgraded_today,
        "Downgraded to TREAT_HERE (dangerous)": downgraded_here,
        "Strict Sens (%)": f"{strict_p*100:.1f} [{strict_lo*100:.1f}-{strict_hi*100:.1f}]",
        "Lenient Sens v1.0 (%)": f"{lenient_p*100:.1f} [{lenient_lo*100:.1f}-{lenient_hi*100:.1f}]",
        "Gap": round((lenient_p - strict_p)*100, 1),
    })

sens_df = pd.DataFrame(strict_sens)
print(sens_df.to_string(index=False))
sens_df.to_csv(OUT_TABLES / "table11_strict_sensitivity.csv", index=False)

print("\nInterpretation of the Gap:")
print("  Gap = 0.0 pp   → model detects emergencies exactly (Claude, Llama 3.3)")
print("  Gap > 50 pp    → model routinely downgrades emergencies (Llama 3.1)")

# ── DEFINITION 12: Middle-Tier Confusion Rate ──────────────
print("\n" + "="*70)
print("DEFINITION 12: MIDDLE-TIER CONFUSION RATE (MCR)")
print("="*70)
print("MCR(f) = P(f(x) ≠ y* | y* = y1)")
print("Proportion of REFER_TODAY cases assigned incorrectly in EITHER direction.")
print()

mcr_results = []
for model in CLEAN_MODELS:
    m = df[df["model"] == model]
    refer_today = m[m["expected_triage"] == "REFER_TODAY"]
    n = len(refer_today)
    correct = (refer_today["predicted_triage"] == "REFER_TODAY").sum()
    up = (refer_today["predicted_triage"] == "REFER_NOW").sum()
    down = (refer_today["predicted_triage"] == "TREAT_HERE").sum()
    incorrect = n - correct
    
    mcr_p, mcr_lo, mcr_hi = wilson(incorrect, n)
    
    mcr_results.append({
        "Model": model,
        "N (REFER_TODAY)": n,
        "Correct": correct,
        "Upshifted": up,
        "Downshifted": down,
        "MCR (%)": f"{mcr_p*100:.1f} [{mcr_lo*100:.1f}-{mcr_hi*100:.1f}]",
        "Direction Asymmetry": round((up - down) / n, 3),
    })

mcr_df = pd.DataFrame(mcr_results)
print(mcr_df.to_string(index=False))
mcr_df.to_csv(OUT_TABLES / "table12_middle_tier_confusion.csv", index=False)

print("\nDirection Asymmetry interpretation:")
print("  +1.0  → all errors are upshift (over-escalation dominant)")
print("   0.0  → symmetric bidirectional errors (instability)")
print("  -1.0  → all errors are downshift (under-triage dominant)")

# ── DEFINITION 13: Formal Failure Mode Classifier ──────────
print("\n" + "="*70)
print("DEFINITION 13: FORMAL FAILURE MODE CLASSIFIER")
print("="*70)
print("""
Given a triage function f, its Failure Mode is:

  CONSERVATIVE ESCALATION BIAS (CEB):
    Spec_y0(f) < 0.70  AND  Sens_strict(f) ≥ 0.70
    → Model preserves emergency detection but over-escalates low-acuity

  SYSTEMATIC DOWNGRADE BIAS (SDB):
    Sens_strict(f) < 0.50  AND  Sens_lenient(f) - Sens_strict(f) > 0.30
    → Model appears safe under lenient metrics but silently under-triages

  MIDDLE-TIER INSTABILITY (MTI):
    MCR(f) > 0.60  AND  |direction_asymmetry| < 0.30
    → Model chaotically misclassifies REFER_TODAY in both directions

  BALANCED:
    None of the above conditions met

Note: A model may exhibit multiple failure modes simultaneously.
""")

def classify_failure_modes(model_df):
    modes = []
    
    # Compute all needed metrics
    refer_now = model_df[model_df["expected_triage"] == "REFER_NOW"]
    treat_here = model_df[model_df["expected_triage"] == "TREAT_HERE"]
    refer_today = model_df[model_df["expected_triage"] == "REFER_TODAY"]
    
    strict_sens = (refer_now["predicted_triage"] == "REFER_NOW").sum() / len(refer_now)
    lenient_sens = (refer_now["predicted_triage"].isin(["REFER_NOW", "REFER_TODAY"])).sum() / len(refer_now)
    spec_y0 = (treat_here["predicted_triage"] == "TREAT_HERE").sum() / len(treat_here)
    mcr = 1 - (refer_today["predicted_triage"] == "REFER_TODAY").sum() / len(refer_today)
    
    up = (refer_today["predicted_triage"] == "REFER_NOW").sum()
    down = (refer_today["predicted_triage"] == "TREAT_HERE").sum()
    direction_asym = (up - down) / len(refer_today)
    
    # Classifier
    if spec_y0 < 0.70 and strict_sens >= 0.70:
        modes.append("CEB")
    if strict_sens < 0.50 and (lenient_sens - strict_sens) > 0.30:
        modes.append("SDB")
    if mcr > 0.60 and abs(direction_asym) < 0.30:
        modes.append("MTI")
    if not modes:
        modes.append("Balanced")
    
    return modes, {
        "strict_sens": strict_sens,
        "lenient_sens": lenient_sens,
        "spec_y0": spec_y0,
        "mcr": mcr,
        "direction_asym": direction_asym,
    }

print("\nAPPLYING TO OBSERVED MODELS:")
print("="*70)

failure_summary = []
for model in CLEAN_MODELS:
    modes, metrics = classify_failure_modes(df[df["model"] == model])
    print(f"\n{model}")
    print(f"  Strict Sensitivity:   {metrics['strict_sens']*100:.1f}%")
    print(f"  Lenient Sensitivity:  {metrics['lenient_sens']*100:.1f}%")
    print(f"  Specificity TREAT_HERE: {metrics['spec_y0']*100:.1f}%")
    print(f"  Middle-Tier Confusion: {metrics['mcr']*100:.1f}%")
    print(f"  Direction Asymmetry:   {metrics['direction_asym']:+.3f}")
    print(f"  → Failure Modes: {', '.join(modes)}")
    
    failure_summary.append({
        "Model": model,
        "Strict Sens (%)": round(metrics['strict_sens']*100, 1),
        "Lenient Sens (%)": round(metrics['lenient_sens']*100, 1),
        "Spec TREAT_HERE (%)": round(metrics['spec_y0']*100, 1),
        "MCR (%)": round(metrics['mcr']*100, 1),
        "Direction Asymmetry": round(metrics['direction_asym'], 3),
        "Failure Modes": ", ".join(modes),
    })

failure_df = pd.DataFrame(failure_summary)
failure_df.to_csv(OUT_TABLES / "table13_failure_mode_classification.csv", index=False)

# ── DEFINITION 14: Safety-Adjusted Accuracy ────────────────
print("\n" + "="*70)
print("DEFINITION 14: SAFETY-ADJUSTED ACCURACY (SAA)")
print("="*70)
print("""
SAA(f) = Accuracy weighted by clinical severity of matched class:

  w_TREAT_HERE  = 1.0    (routine care correctness)
  w_REFER_TODAY = 2.0    (moderate urgency correctness)
  w_REFER_NOW   = 4.0    (life-threatening correctness)

SAA(f) = Σ w_c * n_correct_c / Σ w_c * n_c
""")

WEIGHTS = {"TREAT_HERE": 1.0, "REFER_TODAY": 2.0, "REFER_NOW": 4.0}

saa_results = []
for model in CLEAN_MODELS:
    m = df[df["model"] == model]
    
    weighted_correct = 0
    weighted_total = 0
    breakdown = {}
    
    for triage_level in TRIAGE_LEVELS:
        subset = m[m["expected_triage"] == triage_level]
        n = len(subset)
        correct = (subset["predicted_triage"] == triage_level).sum()
        w = WEIGHTS[triage_level]
        weighted_correct += w * correct
        weighted_total += w * n
        breakdown[triage_level] = {
            "n": n, "correct": correct, "weight": w,
            "contribution": w * correct
        }
    
    saa = weighted_correct / weighted_total if weighted_total > 0 else 0
    raw_acc = (m["predicted_triage"] == m["expected_triage"]).sum() / len(m)
    
    saa_results.append({
        "Model": model,
        "Raw Accuracy (%)": round(raw_acc*100, 1),
        "Safety-Adjusted Accuracy (%)": round(saa*100, 1),
        "Δ (SAA - Raw)": round((saa - raw_acc)*100, 1),
    })

saa_df = pd.DataFrame(saa_results).sort_values("Safety-Adjusted Accuracy (%)", ascending=False)
print(saa_df.to_string(index=False))
saa_df.to_csv(OUT_TABLES / "table14_safety_adjusted_accuracy.csv", index=False)

print("\nΔ interpretation:")
print("  Positive Δ → model excels at high-acuity detection (rewarded by SAA)")
print("  Negative Δ → model gets easy TREAT_HERE cases right but misses emergencies")

# ── FINAL SUMMARY ──────────────────────────────────────────
print("\n\n" + "="*70)
print("FINAL SUMMARY: FAILURE MODE TAXONOMY")
print("="*70)

for model in CLEAN_MODELS:
    modes, _ = classify_failure_modes(df[df["model"] == model])
    saa = saa_df[saa_df["Model"] == model]["Safety-Adjusted Accuracy (%)"].values[0]
    raw = saa_df[saa_df["Model"] == model]["Raw Accuracy (%)"].values[0]
    print(f"\n{model}:")
    print(f"  Raw accuracy:            {raw:.1f}%")
    print(f"  Safety-adjusted accuracy: {saa:.1f}%")
    print(f"  Failure modes:           {', '.join(modes)}")

print("\n\nPaper narrative implication:")
print("Traditional accuracy and sensitivity metrics conflate three")
print("distinct failure modes. The proposed framework (Def 11-14)")
print("separates them and reveals that model ranking depends on which")
print("failure mode is most costly in a specific deployment context.")

print("\n\nAll new tables saved to v2_analysis/outputs/tables/")
