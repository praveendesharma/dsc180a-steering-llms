# Emotion-Vector Geometry (Qwen3-8B)

Jason's geometry analysis for the DSC 180A replication of [*Emotion Concepts and their Function in a Large Language Model*](https://arxiv.org/abs/2604.07729), using Qwen3-8B.

The analysis asks whether the 14 emotion vectors from the team's pipeline show the kind of structure the paper reports. It compares the vectors with cosine similarity and PCA at the team's main layer (block 23 of 36), checks how stable that structure is across layers, and projects held-out stories onto the same axes.

> **No GPU or model download is needed.** The script only reads the saved vectors and pooled activations from extraction run `ab1333f49024705c` and runs in about 10 seconds on a laptop CPU.

## Repository structure

```text
emotion_geometry/
├── README.md
├── geometry.py          # the whole analysis; one command makes every figure
├── requirements.txt
├── figures/             # fig1–fig6 (committed so they can be viewed without running anything)
└── results/
    ├── summary.txt      # numbers quoted in the report and slides
    └── geometry.npz     # all cosine matrices, PCA coordinates and explained variance
```

`data/` (local copy of the extraction archive) and `.venv/` are git-ignored.

## How to run

### 1. Install dependencies

Python 3.10 or newer. From the repository root:

```bash
cd emotion_geometry
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions the committed figures were made with (Python 3.12). Older versions also work: the script was rerun on Python 3.10 with numpy 2.2, scipy 1.15, scikit-learn 1.7 and matplotlib 3.10 and gave an identical `summary.txt`.

### 2. Get the emotion vectors

The script needs two files from the team's extraction archive, `qwen3_8b_emotion_activations_vectors_ab1333f49024705c.zip` (about 1 GB). The download link and archive details are in [`emotion_vector_pipeline/README.md`](../emotion_vector_pipeline/README.md#precomputed-results).

| File | Used for |
| --- | --- |
| `emotion_vectors.npz` | Cosine similarity, PCA and layer comparison (fig 1–5) |
| `story_activations.npz` | Held-out story projection and classification check (fig 6, accuracy in `summary.txt`) |

Unzip the archive into either location below. The script checks them in this order:

1. `emotion_geometry/data/run/`
2. `emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c/` (the pipeline's own output folder)

Or point to any folder with `--run-dir`.

### 3. Run

```bash
python geometry.py
# or
python geometry.py --run-dir /path/to/ab1333f49024705c
```

The script prints the folder it read from and the contents of `results/summary.txt`, then overwrites `figures/` and `results/`. If you get `emotion_vectors.npz not found`, the archive is not in either default folder; pass `--run-dir`.

To check that your run matches the committed one, compare against the saved summary:

```bash
git diff --stat results/summary.txt     # no change = same numbers
```

## Outputs

| File | What it shows |
| --- | --- |
| `fig1_cosine_heatmap_layer23.png` | 14 × 14 cosine similarity of the emotion vectors at block 23, annotated. Rows are ordered by hierarchical clustering. |
| `fig2_cosine_heatmap_layers.png` | The same heatmap at blocks 6, 12, 18, 23, 30 and 35, in the same emotion order |
| `fig3_pca_emotion_vectors_layer23.png` | PCA of the 14 vectors at block 23 (PC1 vs PC2) |
| `fig4_pca_layers.png` | PCA at the same six blocks, with PC signs aligned to block 23 |
| `fig5_layer_geometry.png` | Left: layer-by-layer similarity of the geometry (Spearman r over the 91 pairwise cosines). Right: variance captured by the top PCs at each block. |
| `fig6_heldout_stories_in_pca_plane.png` | Validation + test stories (336) projected onto the fig 3 axes |

### Main numbers (block 23, from `results/summary.txt`)

| Result | Value |
| --- | --- |
| Most similar pairs | angry–frustrated +0.65, afraid–nervous +0.64, desperate–frustrated +0.61 |
| Most dissimilar pairs | frustrated–hopeful −0.69, afraid–proud −0.66, angry–inspired −0.66 |
| Mean off-diagonal cosine | −0.08 |
| Variance explained, PC1 / PC2 | 45% / 17% |
| Geometry similarity to other blocks (Spearman) | 0.94 (block 6) to 1.00 (block 18) |
| Held-out top-1 emotion accuracy | 26.2% (chance 7.1%) |

## Method

1. Load the raw (mean-centered) and unit emotion vectors, shape `(14 emotions, 36 blocks, 4096)`. The script checks that the unit vectors equal raw / norm and that the raw vectors average to zero across emotions.
2. **Cosine similarity:** dot products of the unit vectors at every block.
3. **PCA:** fit on the 14 raw vectors separately at each block. With 14 centered points there are at most 13 components. PC signs are arbitrary, so each block's PCs are flipped to point the same way as block 23's, for display only.
4. **Layer stability:** for each pair of blocks, the Spearman correlation between their 91 pairwise cosines (a representational similarity analysis).
5. **Held-out check:** at block 23, each validation and test story's pooled activation minus the emotion center is scored against every unit vector, and the highest score is the predicted emotion.

## Caveats

- **Different model and setup:** Qwen3-8B in NF4 on a T4, not Claude Sonnet 4.5, with 14 emotions rather than 171. Numbers are not directly comparable with the paper's.
- **No neutral-text correction:** the paper's neutral-transcript PCA step is not implemented.
- **PC1 share is inflated by the small emotion set:** with 14 vectors the variance is split over at most 13 components, so a 45% PC1 is not comparable to the paper's 26% over 171 emotions.
- **Mean-centering builds in mild negative cosines:** the 14 vectors sum to zero, which pulls the average pairwise cosine below zero (about −1/13 ≈ −0.08 for equal norms; observed −0.08). The ±0.6 values in fig 1 are well beyond that.
- **PCA directly on individual stories is dominated by topic and style** (PC1 + PC2 ≈ 13%), so fig 6 projects stories onto the emotion-vector axes instead.
- **Unverified labels:** stories carry the emotion requested at generation, not human-verified labels.
- **Held-out accuracy is only a sanity check:** 26% shows real signal, but this is not a strong classifier.

## AI use

On 2026-12-03, Claude (Opus 5.5, claude.ai) made small changes to `geometry.py`: it added the `--run-dir` option with default folders and a clear missing-data error, and removed a leftover line that deleted an old figure file. It also pinned `requirements.txt` and wrote this README. The analysis logic is unchanged. The edited script was rerun on the extraction data and reproduced `results/summary.txt` exactly. See `AI_USE.md` in the repository root.
