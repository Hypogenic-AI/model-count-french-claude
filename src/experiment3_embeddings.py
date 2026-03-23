"""
Experiment 3: Embedding Space Analysis of French Number Words
==============================================================
Extracts embeddings from a multilingual transformer (XLM-RoBERTa)
for French and English number words 0-99, then analyzes whether the
vigesimal structure creates distinct representational patterns.
"""

import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from num2words import num2words
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

# Config
ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

NUMBERS = list(range(100))
MODEL_NAME = "FacebookAI/xlm-roberta-base"

# Generate number words
french_words = [num2words(n, lang="fr") for n in NUMBERS]
english_words = [num2words(n, lang="en") for n in NUMBERS]

print(f"Loading model: {MODEL_NAME}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval()


def get_embeddings(words: list[str]) -> np.ndarray:
    """Extract [CLS] embeddings for a list of words."""
    embeddings = []
    with torch.no_grad():
        for word in words:
            inputs = tokenizer(word, return_tensors="pt", padding=True, truncation=True).to(device)
            outputs = model(**inputs)
            # Use CLS token embedding
            cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
            embeddings.append(cls_embedding)
    return np.array(embeddings)


def get_mean_embeddings(words: list[str]) -> np.ndarray:
    """Extract mean-pooled embeddings for a list of words."""
    embeddings = []
    with torch.no_grad():
        for word in words:
            inputs = tokenizer(word, return_tensors="pt", padding=True, truncation=True).to(device)
            outputs = model(**inputs)
            attention_mask = inputs["attention_mask"].unsqueeze(-1).float()
            masked_output = outputs.last_hidden_state * attention_mask
            mean_emb = masked_output.sum(dim=1) / attention_mask.sum(dim=1)
            embeddings.append(mean_emb.cpu().numpy().flatten())
    return np.array(embeddings)


# Also analyze tokenization
print("\nAnalyzing tokenization...")
fr_token_counts = []
en_token_counts = []
fr_tokens_detail = []

for n in NUMBERS:
    fr_tokens = tokenizer.tokenize(french_words[n])
    en_tokens = tokenizer.tokenize(english_words[n])
    fr_token_counts.append(len(fr_tokens))
    en_token_counts.append(len(en_tokens))
    fr_tokens_detail.append({"number": n, "word": french_words[n], "tokens": fr_tokens, "count": len(fr_tokens)})

print(f"French avg tokens: {np.mean(fr_token_counts):.2f}")
print(f"English avg tokens: {np.mean(en_token_counts):.2f}")

# Vigesimal range token counts
vig_fr = [fr_token_counts[n] for n in range(70, 100)]
reg_fr = [fr_token_counts[n] for n in range(0, 70)]
print(f"French vigesimal (70-99) avg tokens: {np.mean(vig_fr):.2f}")
print(f"French regular (0-69) avg tokens: {np.mean(reg_fr):.2f}")

# Extract embeddings
print("\nExtracting French embeddings...")
fr_embeddings = get_mean_embeddings(french_words)
print(f"French embeddings shape: {fr_embeddings.shape}")

print("Extracting English embeddings...")
en_embeddings = get_mean_embeddings(english_words)
print(f"English embeddings shape: {en_embeddings.shape}")

# PCA analysis
print("\nRunning PCA...")

# Separate PCA for each language
pca_fr = PCA(n_components=2)
fr_pca = pca_fr.fit_transform(fr_embeddings)
print(f"French PCA variance explained: {pca_fr.explained_variance_ratio_}")

pca_en = PCA(n_components=2)
en_pca = pca_en.fit_transform(en_embeddings)
print(f"English PCA variance explained: {pca_en.explained_variance_ratio_}")

# Joint PCA
all_embeddings = np.vstack([fr_embeddings, en_embeddings])
pca_joint = PCA(n_components=2)
joint_pca = pca_joint.fit_transform(all_embeddings)
fr_joint = joint_pca[:100]
en_joint = joint_pca[100:]
print(f"Joint PCA variance explained: {pca_joint.explained_variance_ratio_}")

# Spearman correlations: does PC1 track numeric value?
fr_spearman_pc1, fr_p_pc1 = spearmanr(NUMBERS, fr_pca[:, 0])
fr_spearman_pc2, fr_p_pc2 = spearmanr(NUMBERS, fr_pca[:, 1])
en_spearman_pc1, en_p_pc1 = spearmanr(NUMBERS, en_pca[:, 0])
en_spearman_pc2, en_p_pc2 = spearmanr(NUMBERS, en_pca[:, 1])

print(f"\nSpearman correlations with numeric value:")
print(f"  French PC1: r={fr_spearman_pc1:.3f} (p={fr_p_pc1:.2e})")
print(f"  French PC2: r={fr_spearman_pc2:.3f} (p={fr_p_pc2:.2e})")
print(f"  English PC1: r={en_spearman_pc1:.3f} (p={en_p_pc1:.2e})")
print(f"  English PC2: r={en_spearman_pc2:.3f} (p={en_p_pc2:.2e})")

# Measure local ordering preservation (consecutive numbers should be neighbors)
def neighbor_accuracy(pca_coords: np.ndarray, numbers: list[int]) -> float:
    """For each number, check if the nearest neighbor in PCA space is n-1 or n+1."""
    correct = 0
    total = 0
    for i in range(1, len(numbers) - 1):
        dists = np.linalg.norm(pca_coords - pca_coords[i], axis=1)
        dists[i] = np.inf  # exclude self
        nearest = np.argmin(dists)
        if nearest == i - 1 or nearest == i + 1:
            correct += 1
        total += 1
    return correct / total

fr_neighbor = neighbor_accuracy(fr_pca, NUMBERS)
en_neighbor = neighbor_accuracy(en_pca, NUMBERS)
print(f"\nNeighbor accuracy (nearest = n±1):")
print(f"  French: {fr_neighbor:.3f}")
print(f"  English: {en_neighbor:.3f}")

# Neighbor accuracy by range
for range_name, start, end in [("0-69 (regular)", 0, 70), ("70-99 (vigesimal)", 70, 100)]:
    subset = list(range(start + 1, end - 1))
    if not subset:
        continue
    correct = 0
    for i in subset:
        dists = np.linalg.norm(fr_pca - fr_pca[i], axis=1)
        dists[i] = np.inf
        nearest = np.argmin(dists)
        if nearest == i - 1 or nearest == i + 1:
            correct += 1
    print(f"  French {range_name}: {correct}/{len(subset)} = {correct/len(subset):.3f}")

# ==========================================
# Visualizations
# ==========================================
print("\nGenerating plots...")

# Color scheme: vigesimal ranges
def get_color(n):
    if 70 <= n <= 79:
        return "red"
    elif 80 <= n <= 89:
        return "orange"
    elif 90 <= n <= 99:
        return "purple"
    elif n < 10:
        return "blue"
    else:
        return "green"

colors = [get_color(n) for n in NUMBERS]

# Plot 1: French PCA with vigesimal highlighting
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

ax = axes[0]
for n in NUMBERS:
    ax.scatter(fr_pca[n, 0], fr_pca[n, 1], c=get_color(n), s=30, alpha=0.7)
    if n % 10 == 0 or (70 <= n <= 99 and n % 5 == 0):
        ax.annotate(f"{n}", (fr_pca[n, 0], fr_pca[n, 1]), fontsize=7, ha="center", va="bottom")

# Draw connecting lines to show ordering
for i in range(len(NUMBERS) - 1):
    ax.plot([fr_pca[i, 0], fr_pca[i+1, 0]], [fr_pca[i, 1], fr_pca[i+1, 1]],
            c="gray", alpha=0.2, linewidth=0.5)

ax.set_title(f"French Number Words (0-99) in XLM-RoBERTa Embedding Space\n"
             f"PC1 explains {pca_fr.explained_variance_ratio_[0]:.1%}, "
             f"PC2 explains {pca_fr.explained_variance_ratio_[1]:.1%}")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='blue', label='0-9'),
    Patch(facecolor='green', label='10-69 (regular)'),
    Patch(facecolor='red', label='70-79 (soixante-dix)'),
    Patch(facecolor='orange', label='80-89 (quatre-vingts)'),
    Patch(facecolor='purple', label='90-99 (quatre-vingt-dix)'),
]
ax.legend(handles=legend_elements, loc="best", fontsize=8)

# Plot 2: English PCA for comparison
ax = axes[1]
for n in NUMBERS:
    ax.scatter(en_pca[n, 0], en_pca[n, 1], c=get_color(n), s=30, alpha=0.7)
    if n % 10 == 0:
        ax.annotate(f"{n}", (en_pca[n, 0], en_pca[n, 1]), fontsize=7, ha="center", va="bottom")

for i in range(len(NUMBERS) - 1):
    ax.plot([en_pca[i, 0], en_pca[i+1, 0]], [en_pca[i, 1], en_pca[i+1, 1]],
            c="gray", alpha=0.2, linewidth=0.5)

ax.set_title(f"English Number Words (0-99) in XLM-RoBERTa Embedding Space\n"
             f"PC1 explains {pca_en.explained_variance_ratio_[0]:.1%}, "
             f"PC2 explains {pca_en.explained_variance_ratio_[1]:.1%}")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.legend(handles=legend_elements, loc="best", fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "embedding_pca_comparison.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'embedding_pca_comparison.png'}")

# Plot 3: Tokenization comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
bar_colors = [get_color(n) for n in NUMBERS]
ax.bar(NUMBERS, fr_token_counts, color=bar_colors, alpha=0.7)
ax.set_xlabel("Number")
ax.set_ylabel("Token Count")
ax.set_title("XLM-RoBERTa Token Count: French Number Words")
ax.axvline(x=69.5, color="red", linestyle="--", alpha=0.5, label="Vigesimal boundary")
ax.legend()

ax = axes[1]
ax.bar(NUMBERS, en_token_counts, color=bar_colors, alpha=0.7)
ax.set_xlabel("Number")
ax.set_ylabel("Token Count")
ax.set_title("XLM-RoBERTa Token Count: English Number Words")
ax.axvline(x=69.5, color="red", linestyle="--", alpha=0.5, label="Reference line (70)")
ax.legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR / "tokenization_comparison.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'tokenization_comparison.png'}")

# Plot 4: PC1 vs numeric value (number line structure)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
ax.scatter(NUMBERS, fr_pca[:, 0], c=colors, s=30, alpha=0.7)
ax.set_xlabel("Numeric Value")
ax.set_ylabel("PC1 Value")
ax.set_title(f"French: PC1 vs Numeric Value (Spearman r={fr_spearman_pc1:.3f})")
ax.axvline(x=69.5, color="red", linestyle="--", alpha=0.5)
ax.axvline(x=79.5, color="red", linestyle="--", alpha=0.3)
ax.axvline(x=89.5, color="red", linestyle="--", alpha=0.3)

ax = axes[1]
ax.scatter(NUMBERS, en_pca[:, 0], c=colors, s=30, alpha=0.7)
ax.set_xlabel("Numeric Value")
ax.set_ylabel("PC1 Value")
ax.set_title(f"English: PC1 vs Numeric Value (Spearman r={en_spearman_pc1:.3f})")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "pc1_vs_value.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'pc1_vs_value.png'}")

# Plot 5: Pairwise distance matrix
from scipy.spatial.distance import cdist

fr_dists = cdist(fr_embeddings, fr_embeddings, metric="cosine")
en_dists = cdist(en_embeddings, en_embeddings, metric="cosine")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
im = ax.imshow(fr_dists, cmap="viridis", aspect="auto")
ax.set_title("French: Cosine Distance Matrix")
ax.set_xlabel("Number")
ax.set_ylabel("Number")
plt.colorbar(im, ax=ax, shrink=0.8)
# Mark vigesimal boundaries
for b in [70, 80, 90]:
    ax.axhline(y=b - 0.5, color="red", linewidth=0.5, alpha=0.7)
    ax.axvline(x=b - 0.5, color="red", linewidth=0.5, alpha=0.7)

ax = axes[1]
im = ax.imshow(en_dists, cmap="viridis", aspect="auto")
ax.set_title("English: Cosine Distance Matrix")
ax.set_xlabel("Number")
ax.set_ylabel("Number")
plt.colorbar(im, ax=ax, shrink=0.8)
for b in [70, 80, 90]:
    ax.axhline(y=b - 0.5, color="red", linewidth=0.5, alpha=0.7)
    ax.axvline(x=b - 0.5, color="red", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "distance_matrix.png", dpi=150, bbox_inches="tight")
print(f"  Saved: {PLOTS_DIR / 'distance_matrix.png'}")

# Save numerical results
results = {
    "model": MODEL_NAME,
    "device": str(device),
    "french_pca_variance": pca_fr.explained_variance_ratio_.tolist(),
    "english_pca_variance": pca_en.explained_variance_ratio_.tolist(),
    "spearman_correlations": {
        "french_pc1": {"r": float(fr_spearman_pc1), "p": float(fr_p_pc1)},
        "french_pc2": {"r": float(fr_spearman_pc2), "p": float(fr_p_pc2)},
        "english_pc1": {"r": float(en_spearman_pc1), "p": float(en_p_pc1)},
        "english_pc2": {"r": float(en_spearman_pc2), "p": float(en_p_pc2)},
    },
    "neighbor_accuracy": {
        "french_overall": float(fr_neighbor),
        "english_overall": float(en_neighbor),
    },
    "tokenization": {
        "french_mean": float(np.mean(fr_token_counts)),
        "english_mean": float(np.mean(en_token_counts)),
        "french_vigesimal_mean": float(np.mean(vig_fr)),
        "french_regular_mean": float(np.mean(reg_fr)),
        "french_details": fr_tokens_detail,
    },
    "french_pca_coords": fr_pca.tolist(),
    "english_pca_coords": en_pca.tolist(),
}

output_path = RESULTS_DIR / "experiment3_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\nResults saved to {output_path}")
print("Done!")
