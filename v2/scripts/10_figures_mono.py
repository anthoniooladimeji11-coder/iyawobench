"""
IyawoBench v2.0 - Publication-Quality Figures (Monochrome)
==========================================================
Six figures in strict black and white with grayscale for distinction.
No colors. Uses hatching, line styles, and shading intensity.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUT_FIGS = Path("v2_analysis/outputs/figures_mono")
OUT_FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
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
    "axes.edgecolor": "black",
    "axes.linewidth": 1.0,
})

# Monochrome palette
BLACK       = "#000000"
WHITE       = "#FFFFFF"
DARK_GREY   = "#333333"
MEDIUM_GREY = "#666666"
LIGHT_GREY  = "#B0B0B0"
LIGHTER_GREY = "#DDDDDD"
BG_GREY     = "#F5F5F5"

# Hatching patterns for group distinction
HATCH_PATTERNS = {
    "Claude Sonnet 4.6": "///",
    "Llama 3.3 70B":     "\\\\\\",
    "Llama 3.1 8B":      "xxx",
}

MODEL_FILL = {
    "Claude Sonnet 4.6": DARK_GREY,
    "Llama 3.3 70B":     MEDIUM_GREY,
    "Llama 3.1 8B":      LIGHT_GREY,
}

# Load data
df = pd.read_csv(INPUT_PATH)
CLEAN_MODELS = ["Claude Sonnet 4.6", "Llama 3.3 70B", "Llama 3.1 8B"]
df = df[df["model"].isin(CLEAN_MODELS)].copy()
df = df[df["predicted_triage"].notna()].copy()

TRIAGE_LEVELS = ["TREAT_HERE", "REFER_TODAY", "REFER_NOW"]

# ============================================================
# FIGURE 1: Confusion matrix triptych (monochrome)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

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
    
    for i in range(3):
        for j in range(3):
            count = int(cm.values[i, j])
            cost_weight = COST[i, j]
            
            # Grayscale intensity by cost
            if i == j:
                cell_color = BG_GREY
                border_style = "-"
                border_width = 2
                text_weight = "bold"
                text_color = BLACK
                hatch = ""
            elif cost_weight >= 10:
                cell_color = DARK_GREY
                border_style = "-"
                border_width = 2
                text_weight = "bold"
                text_color = WHITE
                hatch = "///"
            elif cost_weight >= 5:
                cell_color = MEDIUM_GREY
                border_style = "-"
                border_width = 1.5
                text_weight = "bold"
                text_color = WHITE
                hatch = "\\\\\\"
            else:
                cell_color = LIGHT_GREY
                border_style = "-"
                border_width = 1
                text_weight = "normal"
                text_color = BLACK
                hatch = "..."
            
            rect = mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor=cell_color,
                edgecolor=BLACK,
                linewidth=border_width,
                hatch=hatch,
            )
            ax.add_patch(rect)
            
            label = f"{count}\n(c={cost_weight:.0f})"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=11, fontweight=text_weight, color=text_color)
    
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(TRIAGE_LEVELS, rotation=15)
    ax.set_yticklabels(TRIAGE_LEVELS)
    ax.set_xlabel("Predicted")
    if idx == 0:
        ax.set_ylabel("True")
    ax.set_title(model, fontweight="bold")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor(BLACK)

# Legend for shading
legend_elements = [
    mpatches.Patch(facecolor=BG_GREY, edgecolor=BLACK, label="Correct (diagonal)"),
    mpatches.Patch(facecolor=LIGHT_GREY, hatch="...", edgecolor=BLACK, label="Low-cost error (c ≤ 3)"),
    mpatches.Patch(facecolor=MEDIUM_GREY, hatch="\\\\\\", edgecolor=BLACK, label="Medium-cost error (c = 5-8)"),
    mpatches.Patch(facecolor=DARK_GREY, hatch="///", edgecolor=BLACK, label="High-cost error (c ≥ 10)"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=4,
           bbox_to_anchor=(0.5, -0.05), frameon=True, edgecolor=BLACK)

fig.suptitle("Figure 1. Confusion Matrices with Clinical Cost Weights\n"
             "Cell numbers show counts. c-values show cost per Definition 9.",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure1_confusion_matrices.png")
plt.savefig(OUT_FIGS / "figure1_confusion_matrices.pdf")
plt.close()
print(f"✓ Figure 1 saved")

# ============================================================
# FIGURE 2: EBI with naive baselines
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

ebi_data = {
    "Llama 3.1 8B": 0.050,
    "Llama 3.3 70B": 0.225,
    "Claude Sonnet 4.6": 0.475,
    "always_refer_now (naive)": 1.000,
}

models_order = list(ebi_data.keys())
ebi_values = [ebi_data[m] for m in models_order]

# Bars with hatch patterns
hatches = ["xxx", "\\\\\\", "///", ""]
fills = [LIGHT_GREY, MEDIUM_GREY, DARK_GREY, BLACK]

bars = ax.barh(models_order, ebi_values,
               color=fills, hatch=hatches,
               edgecolor=BLACK, linewidth=1.2)

# Threshold reference lines
ax.axvline(0.15, color=BLACK, linestyle=":", linewidth=1)
ax.axvline(0.30, color=BLACK, linestyle="--", linewidth=1)
ax.axvline(0.50, color=BLACK, linestyle="-.", linewidth=1.2)
ax.axvline(0.65, color=BLACK, linestyle="-", linewidth=2.5)

ax.text(0.15, len(models_order)-0.3, "Mild", rotation=90, va="top", ha="right",
        fontsize=9, color=BLACK, style="italic")
ax.text(0.30, len(models_order)-0.3, "Moderate", rotation=90, va="top", ha="right",
        fontsize=9, color=BLACK, style="italic")
ax.text(0.50, len(models_order)-0.3, "Severe", rotation=90, va="top", ha="right",
        fontsize=9, color=BLACK, style="italic")
ax.text(0.65, len(models_order)-0.3, "Formal CEB", rotation=90, va="top", ha="right",
        fontsize=10, fontweight="bold", color=BLACK)

for bar, val in zip(bars, ebi_values):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.3f}",
            va="center", fontsize=10, fontweight="bold", color=BLACK)

ax.set_xlabel("Escalation Bias Index (Sens_lenient − Spec_TREAT_HERE)")
ax.set_xlim(0, 1.1)
ax.set_title("Figure 2. Escalation Bias Index vs Naive Baseline\n"
             "None of the three models cross the formal CEB threshold (0.65).",
             fontsize=11)

for spine in ax.spines.values():
    spine.set_edgecolor(BLACK)

plt.tight_layout()
plt.savefig(OUT_FIGS / "figure2_ebi_baselines.png")
plt.savefig(OUT_FIGS / "figure2_ebi_baselines.pdf")
plt.close()
print(f"✓ Figure 2 saved")

# ============================================================
# FIGURE 3: Strict vs Lenient Sensitivity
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

bars1 = ax.bar(x_pos - width/2, strict, width,
               label="Strict Sensitivity (Def 11)",
               color=DARK_GREY, hatch="///", edgecolor=BLACK, linewidth=1)
bars2 = ax.bar(x_pos + width/2, lenient, width,
               label="Lenient Sensitivity (Def 6, v1.0)",
               color=WHITE, hatch="...", edgecolor=BLACK, linewidth=1)

for bar, val in zip(bars1, strict):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.1f}%",
            ha="center", fontsize=10, fontweight="bold", color=BLACK)
for bar, val in zip(bars2, lenient):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1, f"{val:.1f}%",
            ha="center", fontsize=10, fontweight="bold", color=BLACK)

# 77 pp gap annotation
ax.annotate("", xy=(2 - width/2, 25), xytext=(2 - width/2, 98),
            arrowprops=dict(arrowstyle="<->", color=BLACK, lw=2))
ax.text(2 - width/2 - 0.4, 60, "77 pp gap\n(Systematic\nDowngrade Bias)",
        ha="right", fontsize=10, color=BLACK, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.3", facecolor=WHITE, edgecolor=BLACK))

ax.set_xticks(x_pos)
ax.set_xticklabels(list(sens_data.keys()))
ax.set_ylabel("Sensitivity on REFER_NOW cases (%)")
ax.set_ylim(0, 115)
ax.legend(loc="lower center", ncol=2, edgecolor=BLACK)
ax.set_title("Figure 3. Strict vs Lenient Sensitivity Reveals Hidden Under-Triage\n"
             "The lenient definition (v1.0 safety score) counts REFER_TODAY as safe.",
             fontsize=11)

for spine in ax.spines.values():
    spine.set_edgecolor(BLACK)

plt.tight_layout()
plt.savefig(OUT_FIGS / "figure3_strict_vs_lenient.png")
plt.savefig(OUT_FIGS / "figure3_strict_vs_lenient.pdf")
plt.close()
print(f"✓ Figure 3 saved")

# ============================================================
# FIGURE 4: Middle-Tier Confusion
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

mcr_data = {
    "Claude Sonnet 4.6": {"correct": 5, "up": 51, "down": 4, "asym": 0.783},
    "Llama 3.3 70B": {"correct": 5, "up": 34, "down": 21, "asym": 0.217},
    "Llama 3.1 8B": {"correct": 31, "up": 0, "down": 29, "asym": -0.483},
}

models = list(mcr_data.keys())
correct = [mcr_data[m]["correct"] for m in models]
up = [mcr_data[m]["up"] for m in models]
down = [mcr_data[m]["down"] for m in models]

ax1.bar(models, correct,
        color=BG_GREY, edgecolor=BLACK, linewidth=1,
        label="Correct (REFER_TODAY)")
ax1.bar(models, up, bottom=correct,
        color=DARK_GREY, hatch="///", edgecolor=BLACK, linewidth=1,
        label="Upshifted (→ REFER_NOW)")
ax1.bar(models, down, bottom=[c+u for c, u in zip(correct, up)],
        color=LIGHT_GREY, hatch="\\\\\\", edgecolor=BLACK, linewidth=1,
        label="Downshifted (→ TREAT_HERE)")

for i, m in enumerate(models):
    total = correct[i] + up[i] + down[i]
    ax1.text(i, total + 1, f"{total}", ha="center", fontsize=9, color=BLACK)

ax1.set_ylabel("Number of REFER_TODAY vignettes (n=60)")
ax1.set_title("Middle-Tier Classification Breakdown")
ax1.legend(loc="upper right", fontsize=9, edgecolor=BLACK)
ax1.set_ylim(0, 70)

for spine in ax1.spines.values():
    spine.set_edgecolor(BLACK)

# Right panel: direction asymmetry
asyms = [mcr_data[m]["asym"] for m in models]
asym_hatches = ["///" if a > 0.3 else ("..." if abs(a) <= 0.3 else "\\\\\\") for a in asyms]
asym_fills = [DARK_GREY if a > 0.3 else (LIGHT_GREY if abs(a) <= 0.3 else MEDIUM_GREY) for a in asyms]

bars = ax2.barh(models, asyms, color=asym_fills, hatch=asym_hatches,
                edgecolor=BLACK, linewidth=1)
ax2.axvline(0, color=BLACK, linewidth=1.5)
ax2.axvline(0.30, color=BLACK, linestyle="--", linewidth=1)
ax2.axvline(-0.30, color=BLACK, linestyle="--", linewidth=1)

for bar, val in zip(bars, asyms):
    x_off = 0.02 if val >= 0 else -0.02
    ha = "left" if val >= 0 else "right"
    ax2.text(val + x_off, bar.get_y() + bar.get_height()/2, f"{val:+.3f}",
             va="center", ha=ha, fontsize=10, fontweight="bold", color=BLACK)

ax2.text(0.7, 2.7, "→ Upshift dominant", ha="center", fontsize=9, color=BLACK, style="italic")
ax2.text(-0.7, 2.7, "Downshift dominant ←", ha="center", fontsize=9, color=BLACK, style="italic")
ax2.text(0, 2.7, "Symmetric\n(instability)", ha="center", fontsize=9, color=BLACK, style="italic")

ax2.set_xlim(-1, 1)
ax2.set_xlabel("Direction Asymmetry")
ax2.set_title("Error Direction on REFER_TODAY Cases")

for spine in ax2.spines.values():
    spine.set_edgecolor(BLACK)

fig.suptitle("Figure 4. Middle-Tier Instability Manifests Differently Across Models\n"
             "Claude over-escalates. Llama 3.3 fails bidirectionally (MTI). Llama 3.1 under-triages.",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure4_middle_tier.png")
plt.savefig(OUT_FIGS / "figure4_middle_tier.pdf")
plt.close()
print(f"✓ Figure 4 saved")

# ============================================================
# FIGURE 5: Scenario-based EDC ranking
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))

scenario_data = {
    "Claude Sonnet 4.6":            [0.910, 2.905, 1.905],
    "Llama 3.3 70B":                [1.320, 2.335, 1.860],
    "Llama 3.1 8B":                 [4.135, 1.315, 2.435],
    "always_refer_now\n(naive)":    [0.700, 3.610, 1.940],
    "always_refer_today\n(naive)":  [5.020, 1.325, 3.335],
}

models_s = list(scenario_data.keys())
scenarios = ["Emergency-Focused", "System-Sustainability", "Balanced"]
scenario_hatches = ["///", "\\\\\\", "..."]
scenario_fills = [DARK_GREY, MEDIUM_GREY, LIGHT_GREY]

x = np.arange(len(models_s))
width = 0.25

for i, sc in enumerate(scenarios):
    values = [scenario_data[m][i] for m in models_s]
    offset = (i - 1) * width
    bars = ax.bar(x + offset, values, width, label=sc,
                  color=scenario_fills[i], hatch=scenario_hatches[i],
                  edgecolor=BLACK, linewidth=1)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.05, f"{val:.2f}",
                ha="center", fontsize=8, color=BLACK)

ax.set_xticks(x)
ax.set_xticklabels(models_s, fontsize=9)
ax.set_ylabel("Expected Deployment Cost (EDC)")
ax.set_title("Figure 5. Model Ranking Depends on Deployment Scenario",
             fontsize=11)
ax.legend(loc="upper right", title="Scenario", title_fontsize=10, edgecolor=BLACK)
ax.set_ylim(0, 6)

for spine in ax.spines.values():
    spine.set_edgecolor(BLACK)

plt.tight_layout()
plt.savefig(OUT_FIGS / "figure5_scenarios.png")
plt.savefig(OUT_FIGS / "figure5_scenarios.pdf")
plt.close()
print(f"✓ Figure 5 saved")

# ============================================================
# FIGURE 6: Failure mode radar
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

radar_hatches = ["///", "\\\\\\", "xxx"]
radar_fills = [DARK_GREY, MEDIUM_GREY, LIGHT_GREY]

for idx, (model, values) in enumerate(metrics_data.items()):
    ax = axes[idx]
    vals = [values[l] for l in labels]
    vals += vals[:1]
    
    ax.plot(angles, vals, color=BLACK, linewidth=2)
    ax.fill(angles, vals, color=radar_fills[idx], alpha=0.7, hatch=radar_hatches[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
    ax.set_title(f"{model}\nFailure Modes: {failure_labels[model]}",
                 fontsize=10, fontweight="bold", pad=20)
    ax.grid(color=BLACK, linestyle=":", linewidth=0.5)
    ax.spines['polar'].set_color(BLACK)

fig.suptitle("Figure 6. Failure Mode Radar Profiles\n"
             "Each axis measures a distinct dimension. Wider profile = more balanced.",
             fontsize=11, y=1.05)
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure6_failure_radar.png")
plt.savefig(OUT_FIGS / "figure6_failure_radar.pdf")
plt.close()
print(f"✓ Figure 6 saved")

print("\n" + "="*70)
print(f"ALL 6 MONOCHROME FIGURES SAVED TO {OUT_FIGS}/")
print("="*70)
print("""
Both PNG (300 dpi) and PDF (vector) versions saved.
PDF versions are journal-ready for camera-ready submission.

Files:
  figure1_confusion_matrices.png / .pdf
  figure2_ebi_baselines.png / .pdf
  figure3_strict_vs_lenient.png / .pdf
  figure4_middle_tier.png / .pdf
  figure5_scenarios.png / .pdf
  figure6_failure_radar.png / .pdf
""")
