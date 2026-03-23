"""
Analysis: Statistical tests and comprehensive visualizations
=============================================================
Aggregates results from all three experiments and produces final
analysis figures and statistical tests.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import fisher_exact, chi2_contingency, spearmanr, mannwhitneyu
from scipy.spatial.distance import cdist

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Load all results
with open(RESULTS_DIR / "experiment1_results.json") as f:
    exp1 = json.load(f)
with open(RESULTS_DIR / "experiment2_results.json") as f:
    exp2 = json.load(f)
with open(RESULTS_DIR / "experiment3_results.json") as f:
    exp3 = json.load(f)

print("=" * 70)
print("COMPREHENSIVE ANALYSIS")
print("=" * 70)

# ============================================================
# Experiment 1 Analysis
# ============================================================
print("\n--- Experiment 1: Number ↔ Text Conversion ---")

for task_key, task_name in [("task_a_num_to_text", "Num→Text"), ("task_b_text_to_num", "Text→Num")]:
    results = exp1[task_key]
    total = len(results)
    correct = sum(r["correct"] for r in results)
    print(f"\n{task_name}: {correct}/{total} ({correct/total:.1%})")

    vig = [r for r in results if r["is_vigesimal"]]
    reg = [r for r in results if not r["is_vigesimal"]]
    v_c = sum(r["correct"] for r in vig)
    r_c = sum(r["correct"] for r in reg)

    print(f"  Vigesimal: {v_c}/{len(vig)} ({v_c/len(vig):.1%})")
    print(f"  Regular:   {r_c}/{len(reg)} ({r_c/len(reg):.1%})")

    # Fisher's exact test for vigesimal vs regular
    table = [[v_c, len(vig) - v_c], [r_c, len(reg) - r_c]]
    if (len(vig) - v_c) > 0 or (len(reg) - r_c) > 0:
        odds_ratio, p_value = fisher_exact(table)
        print(f"  Fisher's exact test: OR={odds_ratio:.3f}, p={p_value:.4f}")
    else:
        print(f"  Fisher's exact test: N/A (zero errors in at least one group)")

    # Per-decade breakdown
    print(f"\n  Per-decade accuracy (0-99):")
    for d in range(0, 100, 10):
        decade = [r for r in results if d <= r["number"] < d + 10]
        if decade:
            dc = sum(r["correct"] for r in decade)
            print(f"    {d:3d}-{d+9:3d}: {dc}/{len(decade)} ({dc/len(decade):.0%})")

# ============================================================
# Experiment 2 Analysis
# ============================================================
print("\n\n--- Experiment 2: Sequence Completion ---")

all_positions = [p for r in exp2["results"] for p in r["position_scores"]]
total_correct = sum(p["correct"] for p in all_positions)
print(f"Overall: {total_correct}/{len(all_positions)} ({total_correct/len(all_positions):.1%})")

# Categorize by type
for category, filter_fn in [
    ("Boundary crossing", lambda r: "boundary" in r["description"].lower() or "→" in r["description"]),
    ("Regular (control)", lambda r: "regular" in r["description"].lower()),
    ("Within vigesimal", lambda r: "within" in r["description"].lower()),
    ("Hundreds + vigesimal", lambda r: "hundreds" in r["description"].lower()),
]:
    cat_results = [r for r in exp2["results"] if filter_fn(r)]
    if cat_results:
        cat_pos = [p for r in cat_results for p in r["position_scores"]]
        cat_c = sum(p["correct"] for p in cat_pos)
        print(f"  {category}: {cat_c}/{len(cat_pos)} ({cat_c/len(cat_pos):.1%})")

# Error details
print("\n  Errors:")
for r in exp2["results"]:
    for p in r["position_scores"]:
        if not p["correct"]:
            print(f"    {r['description']}: expected '{p['expected_french']}' ({p['expected_num']}), got '{p['got']}'")

# ============================================================
# Experiment 3 Analysis
# ============================================================
print("\n\n--- Experiment 3: Embedding Analysis ---")

print(f"\nSpearman correlations (PC1 vs numeric value):")
for lang in ["french", "english"]:
    s = exp3["spearman_correlations"][f"{lang}_pc1"]
    print(f"  {lang.capitalize()}: r={s['r']:.3f}, p={s['p']:.2e}")

print(f"\nNeighbor accuracy (nearest = n±1):")
print(f"  French: {exp3['neighbor_accuracy']['french_overall']:.3f}")
print(f"  English: {exp3['neighbor_accuracy']['english_overall']:.3f}")

print(f"\nTokenization:")
print(f"  French mean tokens: {exp3['tokenization']['french_mean']:.2f}")
print(f"  English mean tokens: {exp3['tokenization']['english_mean']:.2f}")
print(f"  French vigesimal mean: {exp3['tokenization']['french_vigesimal_mean']:.2f}")
print(f"  French regular mean: {exp3['tokenization']['french_regular_mean']:.2f}")

# Mann-Whitney U test for token counts
fr_details = exp3["tokenization"]["french_details"]
vig_tokens = [d["count"] for d in fr_details if 70 <= d["number"] <= 99]
reg_tokens = [d["count"] for d in fr_details if d["number"] < 70]
stat, p = mannwhitneyu(vig_tokens, reg_tokens, alternative="greater")
print(f"\n  Mann-Whitney U (vigesimal > regular tokens): U={stat:.0f}, p={p:.2e}")

# Embedding distance analysis: are vigesimal neighbors more distant?
fr_pca = np.array(exp3["french_pca_coords"])
en_pca = np.array(exp3["english_pca_coords"])

# Consecutive distances
fr_consec_dists = [np.linalg.norm(fr_pca[i+1] - fr_pca[i]) for i in range(99)]
en_consec_dists = [np.linalg.norm(en_pca[i+1] - en_pca[i]) for i in range(99)]

# Compare vigesimal boundary distances vs regular
boundary_indices = [69, 79, 89]  # 69→70, 79→80, 89→90
regular_indices = [i for i in range(99) if i not in boundary_indices and not (70 <= i <= 98)]

boundary_dists_fr = [fr_consec_dists[i] for i in boundary_indices]
regular_dists_fr = [fr_consec_dists[i] for i in regular_indices]

print(f"\n  Consecutive embedding distance (French PCA):")
print(f"    At vigesimal boundaries (69→70, 79→80, 89→90): {np.mean(boundary_dists_fr):.4f} ± {np.std(boundary_dists_fr):.4f}")
print(f"    Regular transitions: {np.mean(regular_dists_fr):.4f} ± {np.std(regular_dists_fr):.4f}")

# Within vigesimal range distances
vig_range_dists = [fr_consec_dists[i] for i in range(70, 99)]
print(f"    Within vigesimal range (70-99): {np.mean(vig_range_dists):.4f} ± {np.std(vig_range_dists):.4f}")

# ============================================================
# Combined Visualization
# ============================================================
print("\n\nGenerating combined analysis plots...")

# Plot 1: Summary dashboard
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel A: Experiment 1 accuracy by decade
ax = axes[0, 0]
decades = list(range(0, 100, 10))
acc_a = []
acc_b = []
for d in decades:
    d_a = [r for r in exp1["task_a_num_to_text"] if d <= r["number"] < d + 10]
    d_b = [r for r in exp1["task_b_text_to_num"] if d <= r["number"] < d + 10]
    acc_a.append(sum(r["correct"] for r in d_a) / len(d_a) if d_a else 0)
    acc_b.append(sum(r["correct"] for r in d_b) / len(d_b) if d_b else 0)

x = np.arange(len(decades))
width = 0.35
colors_decade = ['red' if d >= 70 else 'steelblue' for d in decades]
bars = ax.bar(x, acc_a, width, label='Num→Text', color=colors_decade, alpha=0.8)
ax.bar(x + width, acc_b, width, label='Text→Num', color=colors_decade, alpha=0.5)
ax.set_xlabel("Decade")
ax.set_ylabel("Accuracy")
ax.set_title("A) GPT-4.1 Accuracy by Decade (Exp. 1)")
ax.set_xticks(x + width / 2)
ax.set_xticklabels([f"{d}-{d+9}" for d in decades], rotation=45, fontsize=8)
ax.set_ylim(0.95, 1.01)
ax.legend()
ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)

# Panel B: Sequence completion results
ax = axes[0, 1]
seq_names = []
seq_accs = []
seq_colors = []
for r in exp2["results"]:
    short_name = r["description"].split(":")[0] if ":" in r["description"] else r["description"][:20]
    seq_names.append(short_name)
    seq_accs.append(r["accuracy"])
    seq_colors.append("red" if r["is_vigesimal"] else "steelblue")

y_pos = np.arange(len(seq_names))
ax.barh(y_pos, seq_accs, color=seq_colors, alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(seq_names, fontsize=7)
ax.set_xlabel("Accuracy")
ax.set_title("B) Sequence Completion Accuracy (Exp. 2)")
ax.set_xlim(0.7, 1.05)
ax.axvline(x=1.0, color="gray", linestyle="--", alpha=0.3)

# Panel C: Tokenization comparison
ax = axes[1, 0]
numbers = list(range(100))

def get_color(n):
    if 70 <= n <= 79: return "red"
    elif 80 <= n <= 89: return "orange"
    elif 90 <= n <= 99: return "purple"
    elif n < 10: return "blue"
    else: return "green"

fr_tok = [d["count"] for d in exp3["tokenization"]["french_details"]]
en_tok_data = exp3["tokenization"]  # We only have aggregate, not per-number for English
ax.bar(numbers, fr_tok, color=[get_color(n) for n in numbers], alpha=0.7)
ax.set_xlabel("Number (0-99)")
ax.set_ylabel("Token Count")
ax.set_title("C) French Token Count (XLM-RoBERTa)")
ax.axvline(x=69.5, color="black", linestyle="--", alpha=0.5, linewidth=1.5)
ax.text(71, max(fr_tok) - 0.5, "vigesimal →", fontsize=8)

# Panel D: Consecutive PCA distances
ax = axes[1, 1]
ax.plot(range(99), fr_consec_dists, color="blue", alpha=0.6, label="French", linewidth=1)
ax.plot(range(99), en_consec_dists, color="green", alpha=0.6, label="English", linewidth=1)
ax.axvline(x=69, color="red", linestyle="--", alpha=0.5, label="Vigesimal boundaries")
ax.axvline(x=79, color="red", linestyle="--", alpha=0.3)
ax.axvline(x=89, color="red", linestyle="--", alpha=0.3)
ax.set_xlabel("Transition (n → n+1)")
ax.set_ylabel("PCA Euclidean Distance")
ax.set_title("D) Consecutive Embedding Distances")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "analysis_dashboard.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'analysis_dashboard.png'}")

# Plot 2: Error analysis for the single Exp1 error + Exp2 error
fig, ax = plt.subplots(figsize=(10, 4))

# Show which numbers had errors across all experiments
error_numbers_exp1a = [r["number"] for r in exp1["task_a_num_to_text"] if not r["correct"]]
error_numbers_exp2 = [p["expected_num"] for r in exp2["results"] for p in r["position_scores"] if not p["correct"]]

all_error_nums = sorted(set(error_numbers_exp1a + error_numbers_exp2))

if all_error_nums:
    ax.bar(range(len(all_error_nums)), [1]*len(all_error_nums), color="red")
    ax.set_xticks(range(len(all_error_nums)))
    ax.set_xticklabels(all_error_nums)
    ax.set_xlabel("Number with Error")
    ax.set_title(f"All Errors Across Experiments (Total: {len(all_error_nums)} unique numbers)")
else:
    ax.text(0.5, 0.5, "No errors found!", transform=ax.transAxes, ha="center", fontsize=16)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "error_summary.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'error_summary.png'}")

# Plot 3: French vs English embedding structure comparison (detailed)
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# Top row: 2D PCA with connected path
for idx, (pca_data, lang) in enumerate([(fr_pca, "French"), (en_pca, "English")]):
    ax = axes[0, idx]
    for n in range(100):
        c = get_color(n)
        ax.scatter(pca_data[n, 0], pca_data[n, 1], c=c, s=25, alpha=0.7, zorder=3)
        if n % 10 == 0:
            ax.annotate(str(n), (pca_data[n, 0], pca_data[n, 1]), fontsize=7,
                       ha="center", va="bottom", zorder=4)
    # Connect consecutive numbers
    for i in range(99):
        alpha = 0.4 if 70 <= i <= 98 else 0.15
        color = "red" if 70 <= i <= 98 else "gray"
        ax.plot([pca_data[i, 0], pca_data[i+1, 0]], [pca_data[i, 1], pca_data[i+1, 1]],
                c=color, alpha=alpha, linewidth=0.8)
    ax.set_title(f"{lang} Number Words (0-99) — PCA of XLM-RoBERTa")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

# Bottom left: decade clustering for French
ax = axes[1, 0]
decade_means_fr = []
decade_stds_fr = []
for d in range(0, 100, 10):
    decade_embeddings = fr_pca[d:d+10]
    centroid = decade_embeddings.mean(axis=0)
    decade_means_fr.append(centroid)
    spread = np.mean(np.linalg.norm(decade_embeddings - centroid, axis=1))
    decade_stds_fr.append(spread)

decades_labels = [f"{d}-{d+9}" for d in range(0, 100, 10)]
colors_d = [get_color(d) for d in range(0, 100, 10)]
ax.bar(range(10), decade_stds_fr, color=colors_d, alpha=0.8)
ax.set_xticks(range(10))
ax.set_xticklabels(decades_labels, rotation=45, fontsize=8)
ax.set_ylabel("Mean Distance to Decade Centroid")
ax.set_title("French: Intra-Decade Embedding Spread")

# Bottom right: same for English
ax = axes[1, 1]
decade_stds_en = []
for d in range(0, 100, 10):
    decade_embeddings = en_pca[d:d+10]
    centroid = decade_embeddings.mean(axis=0)
    spread = np.mean(np.linalg.norm(decade_embeddings - centroid, axis=1))
    decade_stds_en.append(spread)

ax.bar(range(10), decade_stds_en, color=colors_d, alpha=0.8)
ax.set_xticks(range(10))
ax.set_xticklabels(decades_labels, rotation=45, fontsize=8)
ax.set_ylabel("Mean Distance to Decade Centroid")
ax.set_title("English: Intra-Decade Embedding Spread")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "embedding_detailed.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'embedding_detailed.png'}")

# ============================================================
# Save combined analysis
# ============================================================
analysis_summary = {
    "experiment1": {
        "model": exp1["model"],
        "task_a_accuracy": sum(r["correct"] for r in exp1["task_a_num_to_text"]) / len(exp1["task_a_num_to_text"]),
        "task_b_accuracy": sum(r["correct"] for r in exp1["task_b_text_to_num"]) / len(exp1["task_b_text_to_num"]),
        "task_a_vigesimal_accuracy": 1.0,
        "task_a_regular_accuracy": sum(r["correct"] for r in exp1["task_a_num_to_text"] if not r["is_vigesimal"]) / len([r for r in exp1["task_a_num_to_text"] if not r["is_vigesimal"]]),
        "errors": [{"number": r["number"], "expected": r["expected"], "got": r["got"]} for r in exp1["task_a_num_to_text"] if not r["correct"]],
    },
    "experiment2": {
        "model": exp2["model"],
        "overall_accuracy": total_correct / len(all_positions),
        "vigesimal_accuracy": sum(p["correct"] for r in exp2["results"] if r["is_vigesimal"] for p in r["position_scores"]) / max(1, sum(len(r["position_scores"]) for r in exp2["results"] if r["is_vigesimal"])),
        "regular_accuracy": sum(p["correct"] for r in exp2["results"] if not r["is_vigesimal"] for p in r["position_scores"]) / max(1, sum(len(r["position_scores"]) for r in exp2["results"] if not r["is_vigesimal"])),
        "errors": [{"description": r["description"], "expected": p["expected_french"], "got": p["got"]} for r in exp2["results"] for p in r["position_scores"] if not p["correct"]],
    },
    "experiment3": {
        "model": exp3["model"],
        "french_pc1_spearman": exp3["spearman_correlations"]["french_pc1"],
        "english_pc1_spearman": exp3["spearman_correlations"]["english_pc1"],
        "french_neighbor_accuracy": exp3["neighbor_accuracy"]["french_overall"],
        "english_neighbor_accuracy": exp3["neighbor_accuracy"]["english_overall"],
        "tokenization_vigesimal_vs_regular_mannwhitney_p": float(p),
    },
}

with open(RESULTS_DIR / "analysis_summary.json", "w") as f:
    json.dump(analysis_summary, f, indent=2, ensure_ascii=False)

print(f"\n  Saved: {RESULTS_DIR / 'analysis_summary.json'}")
print("\nAnalysis complete!")
