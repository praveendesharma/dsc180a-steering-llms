# Qwen3 Emotion Concepts and Activation Steering

DSC 180A Quarter 1 replication of [*Emotion Concepts and their Function in a Large Language Model*](https://arxiv.org/abs/2604.07729) using Qwen3-8B.

- [Emotion vector pipeline](#qwen3-8b-emotion-vector-pipeline) covers the 1,120-story dataset, manual inspection, activation extraction, and precomputed emotion vectors.
- [Context and token-position analysis](#context-and-token-position) tests how emotion scores vary across tokens and layers in matched prompts.


===Jason Section===
## For Emotion Vector Geometry (cosine similarity, PCA, layer stability):
Navigate to `/emotion_geometry` and peruse the `README.md` file in it. It uses the saved vectors from
`/emotion_vector_pipeline` and needs no GPU. After placing the extraction archive (see that README):

```bash
cd emotion_geometry
pip install -r requirements.txt
python geometry.py            # writes figures/fig1–fig6 and results/summary.txt
```

AI use for this folder: Claude made small edits to `geometry.py` and wrote its README. See `emotion_geometry/README.md` and `AI_USE.md`.

===Jason Section===

See the [AI use log](AI_USE.md) for tool use and testing notes.

## Data and precomputed results

- [Story dataset ZIP](emotion_vector_pipeline/data/qwen3_8b_emotion_stories_1120_v1.zip) contains the accepted story JSONL, generation manifest, attempt log, and coverage summary. The archived manifest lists an initial 100–160 word range that was removed from the final generation checks.
- [Activations and vectors](https://drive.google.com/file/d/1L0kDEvq-fdpbWRxFUrWswGPEDSkiFMpu/view?usp=sharing) are available for extraction run `ab1333f49024705c`. Extract the archive into `outputs/emotion_extraction/ab1333f49024705c/` relative to `emotion_vector_pipeline/`. The two main outputs are `story_activations.npz` and `emotion_vectors.npz`. The archive also includes `stories.jsonl` and run metadata.

Qwen3-8B generated **1,120 stories** across 14 emotions and 20 topics, with four stories per emotion–topic pair. The emotion field records the intended label. Splits are assigned by topic.

| Split | Topic IDs | Stories |
| --- | --- | ---: |
| Train | 0–13 | 784 |
| Validation | 14–16 | 168 |
| Test | 17–19 | 168 |

## Qwen3-8B Emotion Vector Pipeline

This pipeline generates stories that convey emotions indirectly, supports qualitative inspection, and constructs emotion vectors from pooled residual-stream activations.

### Notebooks

| Notebook | Purpose | Environment |
| --- | --- | --- |
| [01 · Generate stories](emotion_vector_pipeline/01_generate_emotion_stories_colab.ipynb) | Generate and screen stories, retry rejected batches, and save checkpoints. | Colab with an NVIDIA CUDA GPU |
| [02 · Inspect stories](emotion_vector_pipeline/02_inspect_emotion_stories.ipynb) | Read the ZIP or extracted JSONL, sample up to 10 stories per emotion with a fixed seed, and display each story alongside its intended emotion and topic for qualitative inspection. | Jupyter or Colab on CPU |
| [03 · Extract activations and vectors](emotion_vector_pipeline/03_extract_emotion_vectors.ipynb) | Validate the dataset, pool activations, and export raw and unit-normalized emotion vectors. | Jupyter or Colab with an NVIDIA CUDA GPU |

The generation and extraction notebooks include dependency installation cells for Transformers, Accelerate, and bitsandbytes. Open them on a CUDA runtime with PyTorch available. Use the saved artifacts for downstream analyses. To recompute activations, run the following from the repository root to place the JSONL at the extraction notebook's default path:

```bash
cd emotion_vector_pipeline
unzip -j data/qwen3_8b_emotion_stories_1120_v1.zip \
  emotion_stories_qwen_full1120.jsonl -d data
```

Run the extraction notebook with its kernel working directory set to `emotion_vector_pipeline/`, or set `DATA_PATH` to the extracted JSONL in your environment.

### Extraction and vector construction

Qwen3-8B reads each story as plain text. Hooks capture each decoder block's residual-stream output, and the notebook averages token activations from the 50th token onward. At each block, each raw emotion vector is the mean activation for that emotion's training stories minus the equally weighted mean across all 14 emotion means. The reference block is index 23 (the 24th of 36 blocks). The saved run used 4-bit NF4 quantization and model revision `b968826d9c46dd6066d109eabc6255188de91218`.

| File | Arrays | Shape |
| --- | --- | --- |
| `story_activations.npz` | `pooled` (story, block, hidden dimension) | `(1120, 36, 4096)` |
| `emotion_vectors.npz` | `raw_vectors`, `unit_vectors` (emotion, block, hidden dimension) | `(14, 36, 4096)` |

Use `emotion_names` and `layer_indices` from `emotion_vectors.npz` to look up the saved order. The [context and token-position analysis](#context-and-token-position) extracts its own token-level activations.

## Context and token position

Daniel’s analysis tests whether emotion scores track the meaning of matched prompts across tokens and layers. The three comparisons test negation (“afraid” versus “not afraid”), a change in outcome (“has spread” versus “is gone”), and a grieving user turn followed by a fixed assistant reply. The analysis loads Qwen3-8B at the revision recorded in the extraction manifest and scores each token by taking the dot product of its centered activation with the unit emotion vector for that layer. It excludes the first token from the comparisons.

### Reproduce the analysis

Use Python 3.10 or newer and an NVIDIA GPU with about 8 GB of memory. Follow the [shared download instructions](#data-and-precomputed-results) to obtain `emotion_vectors.npz` and `manifest.json`. From the repository root, install the dependencies and run the [analysis script](context_token_position/context_token_position.py):

```bash
cd context_token_position
python -m pip install -r requirements.txt
python context_token_position.py \
    --run-dir ../emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c \
    --fig-dir outputs/context_position
```

The first run downloads about 16 GB of model weights. Daniel reported that the analysis took about 20 minutes on a T4. The script saves the figures and `results.json` to the specified output directory. To run the [notebook](context_token_position/04_context_token_position.ipynb) instead, open it on a GPU runtime, set `RUN_DIR` in section 1, and run all cells.

### Results and figures

| Test | Finding in the original Colab run |
| --- | --- |
| Negation | At block 23, the final-token `afraid` score drops from about +12.7 to −8. The drop begins at “not.” |
| Outcome change | At block 23, the final-token `happy` score rises from about −10.6 to +4.2. The scores match until the outcome words. |
| Layer depth | The negation contrast is close to zero in the earliest blocks and grows through the middle and later blocks. |
| User and assistant | At block 23, the user turn scores highest on `guilty`, `desperate`, and `frustrated`. The assistant turn shifts toward `loving`, `proud`, and `hopeful`. |

The [committed figures](context_token_position/figures/) show token scores, layer-by-token heatmaps, the layer profile, and the comparison between user and assistant turns. They come from the original Colab run. The current code skips the empty thinking span when averaging the assistant reply. That updated version has been checked for syntax, and its GPU results are still unverified. Each main comparison uses one matched example, and the script also runs three negation paraphrase pairs.
