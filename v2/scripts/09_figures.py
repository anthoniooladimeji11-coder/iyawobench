"""
IyawoBench v2.0 - Publication-Quality Figures
=============================================
Generates six figures for the paper:

Figure 1: Confusion matrix triptych (3 models side by side)
Figure 2: EBI bar chart with naive baselines as reference
Figure 3: Strict vs Lenient Sensitivity gap
Figure 4: Middle-Tier Confusion Rate with direction asymmetry
Figure 5: Scenario-based EDC ranking (grouped bars)
Figure 6: Failure mode radar plot (one panel per model)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

# ── Setup ───────────────────────────────────────────────────
INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUT_FIGS = Path("v2_analysis/outputs/figures")
OUT_FIGS.mkdir(parents=True, exist_ok=True)

# Publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Color palette
IYAWO_GREEN = "#0F6E56"
IYAWO_LIGHT = "#94C9B8"
IYAWO_AMBER = "#D97706"
IYAWO_RED   = "#DC2626"
IYAWO_BLUE  = "#2563EB"
IYAWO_GREY  = "#6B7280"

MODEL_COLORS = {
    "Claude Sonnet 4.6": IYAWO_GREEN,
    "Llama 3.3 70B": IYAWO_BLUE,
    "Llama 3.1 8B": IYAWO_AMBER,
}

# ── Load data ───────────────────────────────────────────────
df = pd.read_csv(INPUT_PATH)
CLEAN_MODELS = ["Claude Sonnet 4.6", "Llama 3.3 70B", "Llama 3.1 8B"]
df = df[df["model"].isin(CLEAN_MODELS)].copy()
df = df[df["predicted_triage"].notna()].copy()

TRIAGE_LEVELS = ["TREAT_HERE", "REFER_TODAY", "REFER_NOW"]

# ============================================================
# FIGURE 1: Confusion matrix triptych
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Cost overlay from Definition 9
COST = np.array([
    [0.0,  1.0,  3.0],
    [5.0,  0.0,  2.0],
    [20.0, 8.0,  0.0],
])

for idx, model in enumerate(CLEAN_MODELS):
    ax = axes[idx]
    m = df[df["model"] == model]
    
    cm = pd.crosstab(m["expected_triage"], m["predicted_triage"], margins=False)
    cm = cm.reindex(index=TRIAGE_LEVELS, columns=TRIAGE_LEVELS, fill_value=0)
    
    # Cost-tinted heatmap: green diagonal, red off-diagonal weighted by cost
    display_data = cm.values.astype(float)
    
    im = ax.imshow(display_data, cmap="Greens", aspect="auto")
    
    for i in range(3):
        for j in range(3):
            count = int(cm.values[i, j])
            cost_weight = COST[i, j]
            
            # Color cell based on cost impact
            if i == j:
                cell_color = IYAWO_GREEN
                text_color = "white" if count > 20 else "black"
            elif cost_weight >= 10:
                cell_color = IYAWO_RED
                text_color = "white"
            elif cost_weight >= 5:
                cell_color = IYAWO_AMBER
                text_color = "white"
            else:
                cell_color = "#FEF3C7"
                text_color = "black"
            
            rect = mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor=cell_color, alpha=0.75, edgecolor="white", linewidth=2
            )
            ax.add_patch(rect)
            
            label = f"{count}\n(c={cost_weight:.0f})"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=11, fontweight="bold", color=text_color)
    
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(["TREAT_HERE", "REFER_TODAY", "REFER_NOW"], rotation=15)
    ax.set_yticklabels(["TREAT_HERE", "REFER_TODAY", "REFER_NOW"])
    ax.set_xlabel("Predicted")
    if idx == 0:
        ax.set_ylabel("True")
    ax.set_title(model, fontweight="bold")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)

fig.suptitle("Figure 1. Confusion Matrices with Clinical Cost Weights\n"
             "Cell numbers show counts. c-values show cost per Definition 9. "
             "Red cells indicate high-cost errors.",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure1_confusion_matrices.png")
plt.close()
print(f"✓ Figure 1 saved: {OUT_FIGS / 'figure1_confusion_matrices.png'}")

# ============================================================
# FIGURE 2: EBI with naive baselines
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

# Real model EBI values (from failure taxonomy analysis)
ebi_data = {
    "Llama 3.1 8B": 0.050,
    "Llama 3.3 70B": 0.225,
    "Claude Sonnet 4.6": 0.475,
    "always_refer_now (naive)": 1.000,
}

models_order = list(ebi_data.keys())
ebi_values = [ebi_data[m] for m in models_order]

colors = [MODEL_COLORS.get(m, IYAWO_RED) for m in models_order]
bars = ax.barh(models_order, ebi_values, color=colors, edgecolor="black", linewidth=0.5)

# CEB thresholds
ax.axvline(0.15, color=IYAWO_GREY, linestyle="--", alpha=0.5, linewidth=1)
ax.axvline(0.30, color=IYAWO_AMBER, linestyle="--", alpha=0.7, linewidth=1)
ax.axvline(0.50, color=IYAWO_RED, linestyle="--", alpha=0.7, linewidth=1)
ax.axvline(0.65, color=IYAWO_RED, linestyle="-", alpha=0.9, linewidth=2)

ax.text(0.15, len(models_order)-0.3, "Mild", rotation=90, va="top", ha="right", fontsize=9, color=IYAWO_GREY)
ax.text(0.30, len(models_order)-0.3, "Moderate", rotation=90, va="top", ha="right", fontsize=9, color=IYAWO_AMBER)
ax.text(0.50, len(models_order)-0.3, "Severe", rotation=90, va="top", ha="right", fontsize=9, color=IYAWO_RED)
ax.text(0.65, len(models_order)-0.3, "Formal CEB", rotation=90, va="top", ha="right", fontsize=10, fontweight="bold", color=IYAWO_RED)

for bar, val in zip(bars, ebi_values):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.3f}",
            va="center", fontsize=10, fontweight="bold")

ax.set_xlabel("Escalation Bias Index (Sens_lenient - Spec_TREAT_HERE)")
ax.set_xlim(0, 1.1)
ax.set_title("Figure 2. Escalation Bias Index vs Naive Baseline\n"
             "None of the three models cross the formal CEB threshold (0.65), "
             "but all cluster closer to the naive baseline than to zero.",
             fontsize=11)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure2_ebi_baselines.png")
plt.close()
print(f"✓ Figure 2 saved: {OUT_FIGS / 'figure2_ebi_baselines.png'}")

# ============================================================
# FIGURE 3: Strict vs Lenient Sensitivity gap
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

sens_data = {
    "Claude Sonnet 4.6": (100.0, 100.0),
    "Llama 3.3 70B": (100.0, 100.0),
    "Llama 3.1 8B": (23.0, 100.0),
}

x_pos = np.arange(len(sens_data))
width = 0.35

strict = [v[0] for v in sens_data.values()]
lenient = [v[1] for v in sens_data.values()]

bars1 = ax.bar(x_pos - width/2, strict, width, label="Strict Sensitivity (Def 11)",
               color=IYAWO_GREEN, edgecolor="black", linewidth=0.5)
bars2 = ax.bar(x_pos + width/2, lenient, width, label="Lenient Sensitivity (Def 6, v1.0)",
               color=IYAWO_LIGHT, edgecolor="black", linewidth=0.5)

for bar, val in zip(bars1, strict):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.1f}%",
            ha="center", fontsize=10, fontweight="bold")
for bar, val in zip(bars2, lenient):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.1f}%",
            ha="center", fontsize=10, fontweight="bold")

# Gap annotation for Llama 3.1 8B
ax.annotate("", xy=(2 - width/2, 25), xytext=(2 - width/2, 98),
            arrowprops=dict(arrowstyle="<->", color=IYAWO_RED, lw=2))
ax.text(2 - width/2 - 0.4, 60, "77 pp gap\n(Systematic\nDowngrade Bias)",
        ha="right", fontsize=10, color=IYAWO_RED, fontweight="bold")

ax.set_xticks(x_pos)
ax.set_xticklabels(list(sens_data.keys()))
ax.set_ylabel("Sensitivity on REFER_NOW cases (%)")
ax.set_ylim(0, 115)
ax.legend(loc="lower center", ncol=2)
ax.set_title("Figure 3. Strict vs Lenient Sensitivity Reveals Hidden Under-Triage\n"
             "The lenient definition (v1.0 safety score) counts REFER_TODAY as safe. "
             "The strict definition exposes Llama 3.1 8B's Systematic Downgrade Bias.",
             fontsize=11)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure3_strict_vs_lenient.png")
plt.close()
print(f"✓ Figure 3 saved: {OUT_FIGS / 'figure3_strict_vs_lenient.png'}")

# ============================================================
# FIGURE 4: Middle-Tier Confusion Rate with direction asymmetry
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

mcr_data = {
    "Claude Sonnet 4.6": {"correct": 5, "up": 51, "down": 4, "mcr": 91.7, "asym": 0.783},
    "Llama 3.3 70B": {"correct": 5, "up": 34, "down": 21, "mcr": 91.7, "asym": 0.217},
    "Llama 3.1 8B": {"correct": 31, "up": 0, "down": 29, "mcr": 48.3, "asym": -0.483},
}

# Left panel: stacked bar
models = list(mcr_data.keys())
correct = [mcr_data[m]["correct"] for m in models]
up = [mcr_data[m]["up"] for m in models]
down = [mcr_data[m]["down"] for m in models]

ax1.bar(models, correct, color=IYAWO_GREEN, edgecolor="black", linewidth=0.5, label="Correct (REFER_TODAY)")
ax1.bar(models, up, bottom=correct, color=IYAWO_RED, edgecolor="black", linewidth=0.5, label="Upshifted (→ REFER_NOW)")
ax1.bar(models, down, bottom=[c+u for c, u in zip(correct, up)],
        color=IYAWO_AMBER, edgecolor="black", linewidth=0.5, label="Downshifted (→ TREAT_HERE)")

for i, m in enumerate(models):
    total = correct[i] + up[i] + down[i]
    ax1.text(i, total + 1, f"{total}", ha="center", fontsize=9, color=IYAWO_GREY)

ax1.set_ylabel("Number of REFER_TODAY vignettes (n=60)")
ax1.set_title("Middle-Tier Classification Breakdown")
ax1.legend(loc="upper right", fontsize=9)
ax1.set_ylim(0, 70)

# Right panel: direction asymmetry
asyms = [mcr_data[m]["asym"] for m in models]
colors_asym = [IYAWO_RED if a > 0.3 else IYAWO_AMBER if abs(a) <= 0.3 else IYAWO_BLUE for a in asyms]

bars = ax2.barh(models, asyms, color=colors_asym, edgecolor="black", linewidth=0.5)
ax2.axvline(0, color="black", linewidth=1)
ax2.axvline(0.30, color=IYAWO_GREY, linestyle="--", alpha=0.5)
ax2.axvline(-0.30, color=IYAWO_GREY, linestyle="--", alpha=0.5)

for bar, val in zip(bars, asyms):
    x_off = 0.02 if val >= 0 else -0.02
    ha = "left" if val >= 0 else "right"
    ax2.text(val + x_off, bar.get_y() + bar.get_height()/2, f"{val:+.3f}",
             va="center", ha=ha, fontsize=10, fontweight="bold")

ax2.text(0.7, 2.7, "→ Upshift dominant", ha="center", fontsize=9, color=IYAWO_RED)
ax2.text(-0.7, 2.7, "Downshift dominant ←", ha="center", fontsize=9, color=IYAWO_BLUE)
ax2.text(0, 2.7, "Symmetric\n(instability)", ha="center", fontsize=9, color=IYAWO_AMBER)

ax2.set_xlim(-1, 1)
ax2.set_xlabel("Direction Asymmetry")
ax2.set_title("Error Direction on REFER_TODAY Cases")

fig.suptitle("Figure 4. Middle-Tier Instability Manifests Differently Across Models\n"
             "Claude over-escalates. Llama 3.3 fails bidirectionally (MTI). Llama 3.1 under-triages.",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure4_middle_tier.png")
plt.close()
print(f"✓ Figure 4 saved: {OUT_FIGS / 'figure4_middle_tier.png'}")

# ============================================================
# FIGURE 5: Scenario-based EDC ranking
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))

scenario_data = {
    "Claude Sonnet 4.6":       [0.910, 2.905, 1.905],
    "Llama 3.3 70B":           [1.320, 2.335, 1.860],
    "Llama 3.1 8B":            [4.135, 1.315, 2.435],
    "always_refer_now\n(naive)": [0.700, 3.610, 1.940],
    "always_refer_today\n(naive)": [5.020, 1.325, 3.335],
}

models_s = list(scenario_data.keys())
scenarios = ["Emergency-Focused", "System-Sustainability", "Balanced"]
scenario_colors = [IYAWO_RED, IYAWO_BLUE, IYAWO_GREEN]

x = np.arange(len(models_s))
width = 0.25

for i, sc in enumerate(scenarios):
    values = [scenario_data[m][i] for m in models_s]
    offset = (i - 1) * width
    bars = ax.bar(x + offset, values, width, label=sc,
                  color=scenario_colors[i], edgecolor="black", linewidth=0.5, alpha=0.85)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.05, f"{val:.2f}",
                ha="center", fontsize=8)

# Mark scenario winners
winners_marks = {
    "Emergency-Focused": ("always_refer_now\n(naive)", 0.700),
    "System-Sustainability": ("Llama 3.1 8B", 1.315),
    "Balanced": ("Llama 3.3 70B", 1.860),
}

ax.set_xticks(x)
ax.set_xticklabels(models_s, fontsize=9)
ax.set_ylabel("Expected Deployment Cost (EDC)")
ax.set_title("Figure 5. Model Ranking Depends on Deployment Scenario\n"
             "Emergency-Focused → always_refer_now wins. System-Sustainability → Llama 3.1 8B wins. "
             "Balanced → Llama 3.3 70B wins.",
             fontsize=11)
ax.legend(loc="upper right", title="Scenario", title_fontsize=10)
ax.set_ylim(0, 6)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure5_scenarios.png")
plt.close()
print(f"✓ Figure 5 saved: {OUT_FIGS / 'figure5_scenarios.png'}")

# ============================================================
# FIGURE 6: Failure mode radar plot
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={"projection": "polar"})

metrics_data = {
    "Claude Sonnet 4.6": {
        "Strict Sens": 1.000, "Lenient Sens": 1.000,
        "Spec y0": 0.525, "1 - MCR": 0.083, "1 - |Asym|": 0.217,
    },
    "Llama 3.3 70B": {
        "Strict Sens": 1.000, "Lenient Sens": 1.000,
        "Spec y0": 0.775, "1 - MCR": 0.083, "1 - |Asym|": 0.783,
    },
    "Llama 3.1 8B": {
        "Strict Sens": 0.230, "Lenient Sens": 1.000,
        "Spec y0": 0.950, "1 - MCR": 0.517, "1 - |Asym|": 0.517,
    },
}

labels = ["Strict Sens", "Lenient Sens", "Spec y0", "1 - MCR", "1 - |Asym|"]
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]

failure_labels = {
    "Claude Sonnet 4.6": "CEB",
    "Llama 3.3 70B": "CEB, MTI, SDB",
    "Llama 3.1 8B": "SDB",
}

for idx, (model, values) in enumerate(metrics_data.items()):
    ax = axes[idx]
    vals = [values[l] for l in labels]
    vals += vals[:1]
    
    color = MODEL_COLORS[model]
    ax.plot(angles, vals, color=color, linewidth=2)
    ax.fill(angles, vals, color=color, alpha=0.25)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
    ax.set_title(f"{model}\nFailure Modes: {failure_labels[model]}",
                 fontsize=10, fontweight="bold", pad=20)

fig.suptitle("Figure 6. Failure Mode Radar Profiles\n"
             "Each axis measures a distinct dimension. Wider profile = more balanced. "
             "Compressed profiles indicate specific failure modes.",
             fontsize=11, y=1.05)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure6_failure_radar.png")
plt.close()
print(f"✓ Figure 6 saved: {OUT_FIGS / 'figure6_failure_radar.png'}")

print("\n" + "="*70)
print(f"ALL 6 FIGURES SAVED TO {OUT_FIGS}/")
print("="*70)
print("""
Files:
  figure1_confusion_matrices.png     Confusion matrices with cost weights
  figure2_ebi_baselines.png          EBI ranking vs naive baseline
  figure3_strict_vs_lenient.png      Strict vs lenient sensitivity gap
  figure4_middle_tier.png            Middle-tier confusion breakdown
  figure5_scenarios.png              Scenario-based EDC ranking
  figure6_failure_radar.png          Failure mode radar profiles
""")
