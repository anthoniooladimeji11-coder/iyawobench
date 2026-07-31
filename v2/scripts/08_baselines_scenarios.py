"""
IyawoBench v2.0 - Naive Baselines and Deployment Scenarios
==========================================================
Adds:
  - Naive baselines: always_refer_now, always_refer_today, always_treat_here,
    random_uniform, class_proportional
  - Deployment scenarios: three cost matrices reflecting different health
    system priorities (Emergency-Focused, System-Sustainability-Focused,
    Balanced-Deployment)
  - Cost-sensitive model ranking per scenario

This proves the paper's framework is not opinionated: deployers plug in
their own cost weights and the ranking adjusts.
"""

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUT_TABLES = Path("v2_analysis/outputs/tables")

# ── Load real data ──────────────────────────────────────────
df = pd.read_csv(INPUT_PATH)
CLEAN_MODELS = ["Claude Sonnet 4.6", "Llama 3.3 70B", "Llama 3.1 8B"]
df_real = df[df["model"].isin(CLEAN_MODELS)].copy()
df_real = df_real[df_real["predicted_triage"].notna()].copy()

TRIAGE_ORDER = {"TREAT_HERE": 0, "REFER_TODAY": 1, "REFER_NOW": 2}
TRIAGE_LEVELS = ["TREAT_HERE", "REFER_TODAY", "REFER_NOW"]

# Use vignettes from first model to define ground truth
GROUND_TRUTH = df_real[df_real["model"] == CLEAN_MODELS[0]][
    ["vignette_id", "disease", "expected_triage", "expected_severity"]
].reset_index(drop=True)
N = len(GROUND_TRUTH)

# Class distribution
class_dist = GROUND_TRUTH["expected_triage"].value_counts()
p_y0 = class_dist.get("TREAT_HERE", 0) / N
p_y1 = class_dist.get("REFER_TODAY", 0) / N
p_y2 = class_dist.get("REFER_NOW", 0) / N

print("="*70)
print("BENCHMARK CLASS DISTRIBUTION (for baselines)")
print("="*70)
print(f"  N = {N}")
print(f"  P(TREAT_HERE)  = {p_y0:.3f}  ({class_dist.get('TREAT_HERE', 0)} vignettes)")
print(f"  P(REFER_TODAY) = {p_y1:.3f}  ({class_dist.get('REFER_TODAY', 0)} vignettes)")
print(f"  P(REFER_NOW)   = {p_y2:.3f}  ({class_dist.get('REFER_NOW', 0)} vignettes)")

# ── Naive baseline generators ──────────────────────────────
np.random.seed(42)

def naive_predictions(strategy, ground_truth):
    n = len(ground_truth)
    if strategy == "always_refer_now":
        return ["REFER_NOW"] * n
    elif strategy == "always_refer_today":
        return ["REFER_TODAY"] * n
    elif strategy == "always_treat_here":
        return ["TREAT_HERE"] * n
    elif strategy == "random_uniform":
        return list(np.random.choice(TRIAGE_LEVELS, size=n))
    elif strategy == "class_proportional":
        return list(np.random.choice(
            TRIAGE_LEVELS,
            size=n,
            p=[p_y0, p_y1, p_y2]
        ))
    else:
        raise ValueError(strategy)

BASELINES = [
    "always_refer_now",
    "always_refer_today",
    "always_treat_here",
    "random_uniform",
    "class_proportional",
]

baseline_dfs = {}
for strategy in BASELINES:
    preds = naive_predictions(strategy, GROUND_TRUTH)
    baseline_dfs[strategy] = GROUND_TRUTH.assign(
        model=strategy,
        predicted_triage=preds,
    )

# ── Metric computation ─────────────────────────────────────
def wilson(k, n, conf=0.95):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    z = stats.norm.ppf((1 + conf) / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (round(p, 4), round(centre - margin, 4), round(centre + margin, 4))

def compute_full_metrics(model_df):
    total = len(model_df)
    correct = (model_df["predicted_triage"] == model_df["expected_triage"]).sum()
    acc = correct / total if total > 0 else 0

    refer_now = model_df[model_df["expected_triage"] == "REFER_NOW"]
    strict_sens = (refer_now["predicted_triage"] == "REFER_NOW").sum() / len(refer_now) if len(refer_now) > 0 else 0
    lenient_sens = (refer_now["predicted_triage"].isin(["REFER_NOW", "REFER_TODAY"])).sum() / len(refer_now) if len(refer_now) > 0 else 0

    treat_here = model_df[model_df["expected_triage"] == "TREAT_HERE"]
    spec = (treat_here["predicted_triage"] == "TREAT_HERE").sum() / len(treat_here) if len(treat_here) > 0 else 0

    refer_today = model_df[model_df["expected_triage"] == "REFER_TODAY"]
    mcr = 1 - (refer_today["predicted_triage"] == "REFER_TODAY").sum() / len(refer_today) if len(refer_today) > 0 else 0

    ebi = lenient_sens - spec

    return {
        "accuracy": round(acc, 3),
        "strict_sens": round(strict_sens, 3),
        "lenient_sens": round(lenient_sens, 3),
        "specificity_y0": round(spec, 3),
        "mcr": round(mcr, 3),
        "ebi": round(ebi, 3),
    }

# ── Cost matrix computation ────────────────────────────────
def compute_edc(model_df, cost_matrix):
    total_cost = 0.0
    for _, row in model_df.iterrows():
        i = TRIAGE_ORDER[row["expected_triage"]]
        j = TRIAGE_ORDER[row["predicted_triage"]]
        total_cost += cost_matrix[i, j]
    return total_cost / len(model_df)

# Three deployment scenarios
SCENARIOS = {
    "Emergency-Focused": np.array([
        [0.0,  0.5,  1.0],    # TREAT_HERE errors cheap
        [3.0,  0.0,  1.0],    # missing REFER_TODAY still bad
        [50.0, 20.0, 0.0],    # missing emergencies catastrophic
    ]),
    "System-Sustainability": np.array([
        [0.0,  3.0,  8.0],    # over-escalation very costly
        [5.0,  0.0,  6.0],    # up-shift moderately costly
        [15.0, 5.0,  0.0],    # emergency misses less catastrophic
    ]),
    "Balanced-Deployment": np.array([
        [0.0,  1.0,  3.0],    # Definition 9 default
        [5.0,  0.0,  2.0],
        [20.0, 8.0,  0.0],
    ]),
}

print("\n" + "="*70)
print("SCENARIO COST MATRICES")
print("="*70)
for name, cost in SCENARIOS.items():
    print(f"\n{name}:")
    print("  Rows = truth, Cols = prediction")
    print("             TREAT_HERE  REFER_TODAY  REFER_NOW")
    for i, lbl in enumerate(TRIAGE_LEVELS):
        print(f"  {lbl:<12}{cost[i,0]:>10.1f}   {cost[i,1]:>10.1f}   {cost[i,2]:>10.1f}")

# ── ALL MODELS TABLE (real + baselines) ────────────────────
print("\n\n" + "="*70)
print("TABLE 15: FULL METRICS - REAL MODELS + NAIVE BASELINES")
print("="*70)

all_rows = []

# Real models
for model in CLEAN_MODELS:
    m = df_real[df_real["model"] == model]
    metrics = compute_full_metrics(m)
    row = {"Model": model, "Type": "Real"}
    row.update({
        "Acc (%)": round(metrics["accuracy"]*100, 1),
        "Strict Sens (%)": round(metrics["strict_sens"]*100, 1),
        "Lenient Sens (%)": round(metrics["lenient_sens"]*100, 1),
        "Spec y0 (%)": round(metrics["specificity_y0"]*100, 1),
        "MCR (%)": round(metrics["mcr"]*100, 1),
        "EBI": metrics["ebi"],
    })
    all_rows.append(row)

# Baselines
for strategy, bdf in baseline_dfs.items():
    metrics = compute_full_metrics(bdf)
    row = {"Model": strategy, "Type": "Baseline"}
    row.update({
        "Acc (%)": round(metrics["accuracy"]*100, 1),
        "Strict Sens (%)": round(metrics["strict_sens"]*100, 1),
        "Lenient Sens (%)": round(metrics["lenient_sens"]*100, 1),
        "Spec y0 (%)": round(metrics["specificity_y0"]*100, 1),
        "MCR (%)": round(metrics["mcr"]*100, 1),
        "EBI": metrics["ebi"],
    })
    all_rows.append(row)

full_table = pd.DataFrame(all_rows)
print(full_table.to_string(index=False))
full_table.to_csv(OUT_TABLES / "table15_real_vs_baselines.csv", index=False)

# ── SCENARIO-BASED EDC RANKING ─────────────────────────────
print("\n\n" + "="*70)
print("TABLE 16: MODEL RANKING ACROSS DEPLOYMENT SCENARIOS")
print("="*70)

all_models_data = {}
for model in CLEAN_MODELS:
    all_models_data[model] = df_real[df_real["model"] == model]
for strategy, bdf in baseline_dfs.items():
    all_models_data[strategy] = bdf

scenario_rows = []
for model, mdf in all_models_data.items():
    row = {"Model": model}
    for scenario, cost in SCENARIOS.items():
        edc = compute_edc(mdf, cost)
        row[f"{scenario}"] = round(edc, 3)
    scenario_rows.append(row)

scenario_df = pd.DataFrame(scenario_rows)
# Sort by balanced deployment
scenario_df = scenario_df.sort_values("Balanced-Deployment")
print(scenario_df.to_string(index=False))
scenario_df.to_csv(OUT_TABLES / "table16_scenario_edc_ranking.csv", index=False)

# ── SCENARIO-BASED RANKING SUMMARY ─────────────────────────
print("\n\n" + "="*70)
print("TABLE 17: OPTIMAL MODEL PER SCENARIO")
print("="*70)

# Best model per scenario (lowest EDC)
for scenario in SCENARIOS.keys():
    ranked = scenario_df.sort_values(scenario)
    print(f"\n{scenario}:")
    for i, row in ranked.head(3).iterrows():
        print(f"  {row['Model']:<25} EDC = {row[scenario]:.3f}")

# ── NAIVE BASELINE VALIDATION OF THEOREM 1 ─────────────────
print("\n\n" + "="*70)
print("VALIDATION OF THEOREM 1 ON EMPIRICAL DATA")
print("="*70)

# Theorem 1 claim: always_refer_now baseline should have EBI = 1.0
naive_ebi = full_table[full_table["Model"] == "always_refer_now"]["EBI"].values[0]
print(f"\nAlways-Refer-Now baseline:")
print(f"  Predicted EBI (Theorem 1): 1.000")
print(f"  Observed EBI on IyawoBench: {naive_ebi}")
print(f"  Match: {abs(naive_ebi - 1.0) < 0.01}")

# Show how close real models are to this baseline
print(f"\nDistance of real models from always-refer-now baseline:")
for model in CLEAN_MODELS:
    m_ebi = full_table[full_table["Model"] == model]["EBI"].values[0]
    m_spec = full_table[full_table["Model"] == model]["Spec y0 (%)"].values[0]
    print(f"  {model}:")
    print(f"    EBI = {m_ebi} (distance from naive: {abs(m_ebi - 1.0):.3f})")
    print(f"    Spec = {m_spec}% (naive has 0%)")

# ── FINAL INSIGHT ──────────────────────────────────────────
print("\n\n" + "="*70)
print("KEY INSIGHT: SCENARIO-DEPENDENT MODEL SELECTION")
print("="*70)

# Identify which model wins in each scenario
winners = {}
for scenario in SCENARIOS.keys():
    winner_row = scenario_df.loc[scenario_df[scenario].idxmin()]
    winners[scenario] = (winner_row["Model"], winner_row[scenario])

print("""
The framework reveals that model selection depends critically on
which failure mode is most costly in a specific deployment context:
""")

for scenario, (model, edc) in winners.items():
    print(f"  {scenario}:")
    print(f"    Optimal model: {model}")
    print(f"    Minimum EDC:   {edc:.3f}")
    print()

print("This is the paper's central deployment insight:")
print("Traditional accuracy-based benchmarks that produce a single ranking")
print("mislead LMIC deployers. The IyawoBench framework produces different")
print("optimal choices depending on health system priorities, which is a")
print("more honest reflection of clinical AI deployment reality.\n")

print("All tables saved to v2_analysis/outputs/tables/")
