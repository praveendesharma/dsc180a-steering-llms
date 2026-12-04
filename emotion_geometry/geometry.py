"""Cosine-similarity and PCA geometry of Qwen3-8B emotion vectors across layers.

Input : emotion_vectors.npz and story_activations.npz from extraction run ab1333f49024705c
        (the team's emotion_vector_pipeline). Looked for in --run-dir; by default data/run/,
        then ../emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c/.
Output: figures/*.png, results/geometry.npz, results/summary.txt

Run: python geometry.py [--run-dir PATH]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
DEFAULT_RUN_DIRS = [
    HERE / "data" / "run",
    HERE.parent / "emotion_vector_pipeline" / "outputs" / "emotion_extraction" / "ab1333f49024705c",
]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--run-dir", type=Path, default=None,
                    help="folder holding emotion_vectors.npz and story_activations.npz")
args = parser.parse_args()
candidates = [args.run_dir] if args.run_dir else DEFAULT_RUN_DIRS
RUN = next((d for d in candidates if (d / "emotion_vectors.npz").is_file()), None)
if RUN is None:
    raise SystemExit("emotion_vectors.npz not found in: " + ", ".join(str(d) for d in candidates)
                     + "\nDownload the team's extraction archive (see README.md) and pass --run-dir.")
for needed in ("emotion_vectors.npz", "story_activations.npz"):
    if not (RUN / needed).is_file():
        raise SystemExit(f"{needed} missing from {RUN}")
print(f"Reading vectors from {RUN}")

FIG = HERE / "figures"
RES = HERE / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SHOW_LAYERS = [6, 12, 18, 23, 30, 35]  # 0-based decoder blocks; 23 is the team's main layer
MAIN = 23

# ---------------------------------------------------------------- load
with np.load(RUN / "emotion_vectors.npz", allow_pickle=False) as z:
    emotions = z["emotion_names"].tolist()
    layers = z["layer_indices"].tolist()
    raw = z["raw_vectors"].copy()  # (emotion, layer, hidden), mean-centered across emotions
    unit = z["unit_vectors"].copy()
n_emo, n_layers, _ = raw.shape
assert layers == list(range(n_layers))

# sanity: unit vectors really are raw / norm, and raw vectors are centered across emotions
np.testing.assert_allclose(np.linalg.norm(unit, axis=-1), 1, atol=1e-4)
np.testing.assert_allclose(unit, raw / np.linalg.norm(raw, axis=-1, keepdims=True), atol=1e-4)
assert np.abs(raw.mean(axis=0)).max() < 1e-3

# ---------------------------------------------------------------- cosine similarity per layer
cos = np.einsum("ela,fla->lef", unit, unit)  # (layer, emotion, emotion)
assert np.allclose(np.diagonal(cos, axis1=1, axis2=2), 1, atol=1e-4)

# fixed display order: hierarchical clustering at the main layer, reused for every layer
dist = np.clip(1 - cos[MAIN], 0, None)
np.fill_diagonal(dist, 0)
Z = linkage(squareform((dist + dist.T) / 2, checks=False), "average")
order = leaves_list(optimal_leaf_ordering(Z, squareform((dist + dist.T) / 2, checks=False)))
names = [emotions[i] for i in order]


def heatmap(ax, layer, annotate, cbar=False):
    m = cos[layer][np.ix_(order, order)]
    im = ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(n_emo), names, rotation=90, fontsize=8 if annotate else 6)
    ax.set_yticks(range(n_emo), names, fontsize=8 if annotate else 6)
    ax.set_title(f"Layer {layer}", fontsize=11)
    if annotate:
        for i in range(n_emo):
            for j in range(n_emo):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(m[i, j]) > 0.6 else "black")
    return im


fig, ax = plt.subplots(figsize=(8.5, 7.5))
im = heatmap(ax, MAIN, annotate=True)
ax.set_title(f"Cosine similarity between emotion vectors, Qwen3-8B, layer {MAIN}")
fig.colorbar(im, ax=ax, label="cosine similarity", shrink=0.85)
fig.tight_layout()
fig.savefig(FIG / "fig1_cosine_heatmap_layer23.png", dpi=170)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(14, 10), constrained_layout=True)
for ax, layer in zip(axes.ravel(), SHOW_LAYERS):
    im = heatmap(ax, layer, annotate=False)
fig.suptitle("Emotion-vector cosine similarity across layers (same emotion order in every panel)")
fig.colorbar(im, ax=axes, label="cosine similarity", shrink=0.8, pad=0.02)
fig.savefig(FIG / "fig2_cosine_heatmap_layers.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- PCA of the 14 emotion vectors per layer
iu = np.triu_indices(n_emo, k=1)
coords = np.zeros((n_layers, n_emo, 2))
evr = np.zeros((n_layers, n_emo - 1))  # explained-variance ratio, up to 13 PCs
for l in range(n_layers):
    p = PCA(n_components=n_emo - 1).fit(raw[:, l, :])
    evr[l] = p.explained_variance_ratio_
    coords[l] = p.transform(raw[:, l, :])[:, :2]

# PCA signs are arbitrary: flip each layer's PCs so they point the same way as the main layer's
for l in range(n_layers):
    for k in range(2):
        if np.dot(coords[l, :, k], coords[MAIN, :, k]) < 0:
            coords[l, :, k] *= -1

palette = plt.get_cmap("tab20")
col = {e: palette(i) for i, e in enumerate(emotions)}


def pca_panel(ax, layer, big=False):
    xy = coords[layer]
    # stagger label offsets so tight clusters (e.g. loving / inspired / hopeful) stay readable
    offsets = [(6, 5), (6, -11), (6, -13), (-6, -13), (6, 5), (-6, 8), (-6, 7), (6, 5), (-8, -6), (-4, 10), (-6, 5), (6, 5), (6, 5), (6, 5)]
    for i, e in enumerate(emotions):
        ax.scatter(*xy[i], s=90 if big else 40, color=col[e], edgecolor="k", linewidth=0.5, zorder=3)
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(e, xy[i], xytext=(dx, dy), textcoords="offset points", fontsize=10 if big else 7,
                    ha="left" if dx > 0 else "right")
    ax.axhline(0, color="0.8", lw=0.8, zorder=1)
    ax.axvline(0, color="0.8", lw=0.8, zorder=1)
    ax.set_xlabel(f"PC1 ({evr[layer, 0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({evr[layer, 1]:.0%})")
    ax.set_title(f"Layer {layer}", fontsize=11)


fig, ax = plt.subplots(figsize=(8, 6.5))
pca_panel(ax, MAIN, big=True)
ax.set_title(f"PCA of the 14 emotion vectors, Qwen3-8B, layer {MAIN}")
fig.tight_layout()
fig.savefig(FIG / "fig3_pca_emotion_vectors_layer23.png", dpi=170)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, layer in zip(axes.ravel(), SHOW_LAYERS):
    pca_panel(ax, layer)
fig.suptitle("PCA of emotion vectors across layers (PC signs aligned to layer 23)")
fig.tight_layout()
fig.savefig(FIG / "fig4_pca_layers.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- how similar is the geometry from layer to layer?
# representational similarity: Spearman correlation between the 91 pairwise cosines of two layers
tri = cos[:, iu[0], iu[1]]  # (layer, 91)
layer_sim = np.array([[spearmanr(tri[a], tri[b])[0] for b in range(n_layers)] for a in range(n_layers)])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
im = a1.imshow(layer_sim, vmin=-1, vmax=1, cmap="RdBu_r", origin="lower")
a1.set_xlabel("layer")
a1.set_ylabel("layer")
a1.set_title("Similarity of emotion geometry between layers\n(Spearman r over the 91 pairwise cosines)")
fig.colorbar(im, ax=a1, shrink=0.85)
a2.plot(range(n_layers), evr[:, 0], label="PC1", marker="o", ms=3)
a2.plot(range(n_layers), evr[:, :2].sum(1), label="PC1+PC2", marker="o", ms=3)
a2.plot(range(n_layers), evr[:, :3].sum(1), label="PC1+PC2+PC3", marker="o", ms=3)
a2.axvline(MAIN, color="0.6", ls="--", lw=1)
a2.set_xlabel("layer")
a2.set_ylabel("fraction of variance")
a2.set_title("Variance captured by the top principal components")
a2.legend()
fig.tight_layout()
fig.savefig(FIG / "fig5_layer_geometry.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- held-out stories in the emotion-vector PCA plane (layer 23)
# PCA directly on 1,120 stories is dominated by topic/style (PC1+PC2 ~ 13% of variance), so instead we
# project validation+test stories onto the PC1/PC2 axes fitted on the 14 train-set emotion vectors.
with np.load(RUN / "emotion_vectors.npz", allow_pickle=False) as z:
    center = z["center"][MAIN].copy()
with np.load(RUN / "story_activations.npz", allow_pickle=False) as z:
    X = z["pooled"][:, MAIN, :].copy()  # (1120, hidden)
    s_emo = z["emotions"].copy()
    s_split = z["splits"].copy()
pm = PCA(n_components=n_emo - 1).fit(raw[:, MAIN, :])
axes_2d = pm.components_[:2]
np.testing.assert_allclose((raw[:, MAIN, :] - pm.mean_) @ axes_2d.T, coords[MAIN], atol=1e-3)  # same plane as fig 3
held = s_split != "train"
P = (X - center) @ axes_2d.T
fig, ax = plt.subplots(figsize=(9, 7))
for i, e in enumerate(emotions):
    m = (s_emo == e) & held
    ax.scatter(P[m, 0], P[m, 1], s=14, alpha=0.30, color=col[e], linewidth=0)
    c = P[m].mean(0)
    ax.scatter(*c, s=130, color=col[e], edgecolor="k", linewidth=1.0, zorder=4)
    ax.annotate(e, c, xytext=(7, 6), textcoords="offset points", fontsize=10, weight="bold", zorder=5)
ax.axhline(0, color="0.8", lw=0.8, zorder=0)
ax.axvline(0, color="0.8", lw=0.8, zorder=0)
ax.set_xlabel(f"PC1 of emotion vectors ({evr[MAIN, 0]:.0%} of their variance)")
ax.set_ylabel(f"PC2 ({evr[MAIN, 1]:.0%})")
ax.set_title(f"Held-out stories (validation + test, 336) in the emotion-vector PCA plane, layer {MAIN}\n"
             "dots = individual stories, large markers = per-emotion mean")
fig.tight_layout()
fig.savefig(FIG / "fig6_heldout_stories_in_pca_plane.png", dpi=170)
plt.close(fig)

# sanity check that the vectors carry held-out signal: classify each held-out story by its largest dot product
pred = np.argmax((X[held] - center) @ unit[:, MAIN, :].T, axis=1)
heldout_acc = float(np.mean(np.array(emotions)[pred] == s_emo[held]))

# ---------------------------------------------------------------- numbers for the write-up
np.savez(RES / "geometry.npz", emotions=np.array(emotions), display_order=np.array(names),
         cosine=cos, layer_similarity=layer_sim, pca_coords=coords, explained_variance=evr)

pairs = sorted(((cos[MAIN][i, j], emotions[i], emotions[j]) for i, j in zip(*iu)), reverse=True)
lines = [f"Layer {MAIN} cosine similarity between emotion vectors",
         "Most similar pairs:"] + [f"  {a} - {b}: {c:+.2f}" for c, a, b in pairs[:8]] + \
        ["Most dissimilar pairs:"] + [f"  {a} - {b}: {c:+.2f}" for c, a, b in pairs[-8:]] + \
        ["", "Mean off-diagonal cosine by layer: " +
         ", ".join(f"L{l}={cos[l][iu].mean():+.2f}" for l in SHOW_LAYERS),
         "Variance in PC1/PC2 by layer: " +
         ", ".join(f"L{l}={evr[l, 0]:.0%}/{evr[l, 1]:.0%}" for l in SHOW_LAYERS),
         f"Geometry similarity of layer {MAIN} to others (Spearman): " +
         ", ".join(f"L{l}={layer_sim[MAIN, l]:+.2f}" for l in SHOW_LAYERS),
         f"Held-out (validation+test) top-1 accuracy of argmax_e <story - center, unit vector_e> at layer {MAIN}: {heldout_acc:.1%} (chance {1/n_emo:.1%})",
         "PC1 / PC2 coordinates of emotion vectors at layer 23:"] + \
        [f"  {e:11s} {coords[MAIN, i, 0]:+8.2f} {coords[MAIN, i, 1]:+8.2f}" for i, e in enumerate(emotions)]
(RES / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
