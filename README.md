# Qwen3 Emotion Concepts and Activation Steering

DSC 180A Quarter 1 replication of [*Emotion Concepts and their Function in a Large Language Model*](https://arxiv.org/abs/2604.07729) using Qwen3-8B.

- [Emotion vector pipeline](#qwen3-8b-emotion-vector-pipeline) covers the 1,120-story dataset, manual inspection, activation extraction, and precomputed emotion vectors.
- [Validation and generalization](#validation-and-generalization) tests the vectors on held-out stories and prompt probes.
- [Emotion vector geometry](#emotion-vector-geometry) analyzes cosine similarity, PCA, and layer stability.
- [Context and token-position analysis](#context-and-token-position) tests how emotion scores vary across tokens and layers in matched prompts.
- [Causal steering and LoRA](#causal-steering-and-lora) tests how interventions change model behavior.

See the [AI use log](AI_USE.md) for tool use and testing notes.

## Repository map

| Path | Contents |
| --- | --- |
| `emotion_vector_pipeline/` | Story archive, generation, inspection, and activation extraction |
| `validation_generalization/` | Validation walkthrough, single-part notebooks, and prompt inputs |
| `emotion_geometry/` | CPU analysis script, figures, and saved geometry results |
| `context_token_position/` | Notebook, script, and token-level figures |
| `notebooks/`, `src/`, `scripts/` | Steering and LoRA notebooks, shared Python modules, and Brev GPU runners |
| `results/` | Saved steering, LoRA, and probe outputs |
| `AI_USE.md` | Team AI-use disclosures |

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

## Validation and generalization

Start with the [validation walkthrough](validation_generalization/ABC_validation_walkthrough.ipynb). Use `validation_generalization/` as the working directory so the notebook can find `prompts.json`. In §0.2, point `RUN_DIR` to the directory containing `story_activations.npz` and `emotion_vectors.npz`. From the notebook directory, the shared extraction path is:

```python
RUN_DIR = Path("../emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c")
```

- **Part A on CPU.** Install `numpy scipy scikit-learn matplotlib jupyter` with `python -m pip install`, start Jupyter from `validation_generalization/`, then open the walkthrough and run all cells. It loads the saved activations and skips Parts B and C without CUDA.
- **Parts A–C on Colab.** Select a CUDA GPU runtime, make the cloned repository and unzipped archive available to Colab, and set the notebook working directory and `RUN_DIR` as above. The first setup cell installs the Colab dependencies. Run all cells and confirm `BC_MODE: full` before interpreting the prompt probes. Part A has recorded Qwen3-8B results. The repository describes the B/C prompts as draft and reports CPU dry-run checks for those parts.
- **Optional CPU code check for Parts B and C.** Add `torch`, `transformers>=4.51,<5`, and `accelerate` to your Part A environment, then start Jupyter with `BC_MODE=dryrun jupyter notebook` from `validation_generalization/`. The dry run uses Qwen3-0.6B and random vectors.

The [Part A notebook](validation_generalization/A_heldout_stories.ipynb) and [B/C notebook](validation_generalization/BC_prompt_probes_colab.ipynb) provide separate entry points. Save generated outputs from `outputs/` before ending an ephemeral Colab session.

## Emotion vector geometry

Jason's analysis uses the saved vectors to examine cosine similarity, PCA, and layer stability. From the repository root, run on CPU:

```bash
cd emotion_geometry
python -m pip install -r requirements.txt
python geometry.py --run-dir ../emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c
```

Point `--run-dir` at the extracted directory containing both NPZ files. The script writes figures to `emotion_geometry/figures/` and the summary to `emotion_geometry/results/summary.txt`.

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

## Causal steering and LoRA

### Setup

Tested with Python 3.12.

```bash
git clone https://github.com/praveendesharma/dsc180a-steering-llms.git
cd dsc180a-steering-llms
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` covers `src/` and the laptop notebooks. The pipeline notebooks (01 and 03) install their own pinned versions in their first cell (`transformers<5`, `bitsandbytes`), so run them in Colab or in a separate environment. The GPU notebooks (`steering`, `steering_sweep`, `lora`) need `requirements-gpu.txt` plus a PyTorch build that matches the GPU's CUDA driver.

For the CUDA environment, install a PyTorch build that matches the system first, then run `python -m pip install -r requirements-gpu.txt` from the repository root. To start the notebooks:

```bash
cd notebooks
jupyter notebook
```

### Reproduce the analysis

Run every notebook from inside `notebooks/`. The GPU ones need the unzipped dataset (see [data setup](#data-and-precomputed-results)) and the Drive archive extracted into `emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c/`.

| Step | Notebook | Where to run | Time on a Brev RTX A4000 (16 GB) |
|---|---|---|---|
| 1 | `steering.ipynb` | NVIDIA GPU | ~1 min after the model download. Checks: strength 0 reproduces the baseline; strength 0.5 adds 99.0 per token |
| 2 | `steering_sweep.ipynb` | NVIDIA GPU | ~10 min. Writes `results/steering/sweep_desperate.json` |
| 3 | `lora.ipynb`, then `python lora_compare.py` | NVIDIA GPU | ~4 min. Writes `results/lora/*.json` |
| 4 | `judge.ipynb` | Laptop | ~5 min, 360 Claude calls (120 replies × 3 votes). Needs `ANTHROPIC_API_KEY` in a `.env` file at the repo root (gitignored) |
| 5 | `steering_dataset.ipynb` | NVIDIA GPU | ~22 min. Dataset-topic sweep and layer sweep (8B) |
| 6 | `qwen0p6b.ipynb` | NVIDIA GPU | ~11 min. Qwen3-0.6B vectors, steering and LoRA. Vectors go to `emotion_vector_pipeline/outputs/emotion_extraction_qwen3_0p6b/` |
| 7 | `probe_layers.ipynb` | CPU (any machine with the activation files) | ~1 min. Held-out accuracy by block for both models |
| 8 | `judge_more.ipynb` | Laptop | ~10 min, about 1,500 Claude calls in total |

Copy `results/` back from the GPU machine before step 4.

### LoRA steering extension

From `notebooks/`, open each linked notebook and run its setup cells first. The LoRA extension defaults to the 0.6B configuration. Set `LORA_STEER_MODEL=8b` before executing it for Qwen3-8B. Use the shared story JSONL and extraction archive for the 8B run. The Brev automation lives in [scripts/](scripts/).

See the [LoRA steering notebook](notebooks/lora_steering.ipynb), [paper log-probability notebook](notebooks/paper_logprob.ipynb), and [LoRA steering results](results/lora_steering/RESULTS.md) for the extended analysis.

### Results

`results/` is for the figures and tables used in the report. Pipeline outputs (activations, vectors, cosine-similarity heatmap) go to `emotion_vector_pipeline/outputs/`, which is gitignored because of its size.

**Steering (desperate vector, block 23, 20 prompts):** each reply is scored with 10 yes/no checks (5 for desperation, 5 for coherence, 20 points per yes), judged 3 times by Claude Opus 5.5 with a majority vote. All 3 votes agree on 98.6% of checks. Desperation goes from 0 unsteered to 12 at strength 0.5 and 14 at 1.0, while coherence falls from 100 to 70 and 30 and repeated word pairs rise from 1.4% to 24.8% and 79.8%. A second unsteered reply (another seed) also scores 0 and 100. Plot: `results/steering/dose_response_desperate.png`; table: `dose_response_desperate.csv`.

**LoRA (rank 1, `down_proj` at block 23):** each adapter's B leans toward its own emotion (desperate +0.049, 2nd of 14; calm +0.103, 1st of 14; random directions ≈ ±0.015). The desperate push minus the calm push ranks desperate 1st and calm last of 14. A fired about equally on every emotion's stories, so it did not become a filter. Details: `results/lora/`.

**Held-out stories (`results/probe/`):** guessing each held-out story's emotion (topics 14–19, 336 stories) as the vector it points along most is right 26.2% of the time at block 23 for Qwen3-8B (chance 7.1%) and 23.5% at block 18 for Qwen3-0.6B. Along the desperate vector, desperate stories score highest and calm, happy and proud lowest.

**Steering on the dataset's 20 topics (Qwen3-8B, block 23):** desperation 4 → 22 at strength 0.25 and 41 at 0.5 (18 of 20 replies show a sign), with coherence 100 and 77; the text breaks past 0.5. Held-out topics 14–19 respond as strongly as training topics (46.7 vs 38.6 at 0.5).

**Layer sweep (strength 0.5, 20 dataset-topic prompts):** desperation is highest at blocks 23 and 17 (41 and 39), against 9 at block 5, 27 at block 11, and 13 at blocks 29 and 35 (unsteered 4). Coherence at block 23 is 77; at block 35 it drops to 57. Plot: `results/steering/layer_sweep_desperate.png`.

**Qwen3-0.6B:** the same recipe steers weakly (at most 11–17 desperation, only once coherence has collapsed), and at low strengths 11 of 40 everyday replies turn into refusals. Its rank-1 LoRA behaves like the 8B one: no filter; desperate minus calm lands on the negative-emotion side with calm last.
