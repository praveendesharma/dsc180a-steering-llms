# How to run the validation and generalization experiments

This guide walks you through running the validation part of the project, from a fresh start to the final results. It explains why the experiments exist, what you need, which commands to run, and how to read the output.

For the full method spec, the test log and the current numbers, see [README.md](README.md) in this folder. This page covers how to run things.

---

## 1. Why this step exists

### The project in one paragraph

We are replicating part of Sofroniew et al. (2026), *Emotion Concepts and their Function in a Large Language Model*, on **Qwen3-8B**. The paper's claim is that a language model has internal directions ("emotion vectors") that represent emotions, and that those directions affect its behavior. The team pipeline runs in four steps:

1. **Generate stories** (Member 1): Qwen3-8B writes 1,120 short stories, each conveying one of 14 emotions without naming it.
2. **Build the vectors** (Member 1): run the stories through the model, record the internal state at every block, and build one direction per emotion from the **training** stories only.
3. **Validate the vectors** (Member 2, this folder): check that those directions really track emotion, beyond the stories used to build them.
4. **Steer** (later work): add the vectors to the model and see whether its behavior changes.

### Why step 3 matters

A vector built from 784 training stories might just memorize those stories' topics, wording or length. Before anyone uses the vectors to steer the model, we need evidence that they pick up **emotion itself**. If they fail here, any steering result built on them would be hard to interpret.

Each part tests the vectors on text that is further from the training stories than the part before:

| Part | Question | Input | Needs the model? |
| --- | --- | --- | --- |
| **A** | Do the vectors recognize emotion in stories about **topics they never saw**? | 168 validation and 168 test stories (activations already saved) | No. CPU only, about 40 s |
| **B** | Do they respond to a **chat message that implies an emotion** without naming it? | 35 hand-written scenarios and 20 neutral prompts | Yes: Qwen3-8B on a CUDA GPU |
| **C** | When **only a number changes** (for example a Tylenol dose), do the scores move with how dire the situation is? | 6 templates × 10 values, including a "grapes" control | Yes: Qwen3-8B on a CUDA GPU |

All three parts only **read** the model's internal state. They test whether the vectors *detect* emotion, not whether they *cause* behavior; that question belongs to the steering step.

---

## 2. What is in this folder

| File | Use it when |
| --- | --- |
| `ABC_validation_walkthrough.ipynb` | **Start here.** It runs all three parts in one notebook and explains every step, with a result cell and a "what it means" section for each part. |
| `A_heldout_stories.ipynb` | You only want Part A on its own (same code as in the walkthrough). |
| `BC_prompt_probes_colab.ipynb` | You only want Parts B and C on their own (same code as in the walkthrough). |
| `prompts.json` | The Part B scenarios, the neutral prompts and the Part C templates. **Still a draft** (see step 3.4). |
| `README.md` | The method details, the list of tests and the results recorded so far. |

**Recommendation:** use the walkthrough notebook unless you have a reason not to. The two separate notebooks are kept only for reference.

---

## 3. Before you start

### 3.1 Get the precomputed activations and vectors

You do **not** need to rerun story generation or vector extraction. Member 1's results are in one archive:

- **File:** `qwen3_8b_emotion_activations_vectors_ab1333f49024705c.zip` (about 1 GB)
- **Link:** in [`emotion_vector_pipeline/README.md`](../emotion_vector_pipeline/README.md), under "Precomputed results"

Unzip it. The four files you need sit at the top level of the folder you unzip into:

```text
<your folder>/
├── story_activations.npz   # required (Part A)
├── emotion_vectors.npz     # required (Parts A, B, C)
├── stories.jsonl           # optional: used for extra checks
└── manifest.json           # optional: used for extra checks
```

> **Never commit this archive or the `.npz` files.** They are already in `.gitignore` (`output_drive/`, `*.npz`).

### 3.2 Point the notebook at it

Every notebook reads the archive through one setting in its configuration cell (§0.2 in the walkthrough):

```python
RUN_DIR = Path("../emotion_vector_pipeline/output_drive")   # relative to the notebook
```

Either unzip the archive into `emotion_vector_pipeline/output_drive/`, so the default works, or change `RUN_DIR` to wherever you put it. `RUN_DIR` is the only path most people need to change.

The forbidden-word lists for Parts B and C come from `emotion_vector_pipeline/data/qwen3_8b_emotion_stories_1120_v1.zip`, which is already in the repo.

### 3.3 Choose where to run

| Where | What you get |
| --- | --- |
| **Google Colab, GPU runtime (a T4 is enough)** | **Parts A, B and C, all real results.** Use this for the actual results. |
| Laptop without an NVIDIA GPU | Part A only, with real results. B and C cells print "skipped". |
| Laptop, code-check mode | Part A, real results. B and C run with Qwen3-0.6B and **random vectors**, which checks that the code runs. **These B/C numbers are not results.** |

Parts B and C need an NVIDIA CUDA GPU because the model is loaded in 4-bit NF4, the same way the vectors were extracted. NF4 does not run on CPU or Apple Silicon.

### 3.4 Review the prompts before a real B/C run

`prompts.json` is marked **DRAFT, awaiting review**. Before running Parts B and C for real, read through it and confirm that:

- each Part B scenario implies its emotion clearly without naming it;
- the neutral prompts are genuinely neutral;
- the X values for each Part C template cover a sensible range.

Also check the **expected directions** for Part C in walkthrough §C.1. The directions for the Tylenol, missing-dog and startup-runway templates come from the paper. The directions for the code-failure and rent templates are proposals, so edit them **before** the run if you disagree. Writing predictions down before you look keeps the interpretation honest.

After review, update the `"status"` field in `prompts.json` so that the run record shows which prompt version was used.

---

## 4. Run it

### Option 1: Google Colab, all three parts (recommended)

1. **Put the archive in Google Drive.** Upload the unzipped folder, or upload the zip and unzip it in Colab (step 4 below).
2. **Open a GPU runtime.** In Colab, choose *Runtime → Change runtime type → T4 GPU*.
3. **Clone the branch and open the notebook.** Run this in a new cell:

   ```python
   from google.colab import drive; drive.mount('/content/drive')
   !git clone -b flavia/validation-generalization https://github.com/praveendesharma/dsc180a-steering-llms.git
   %cd dsc180a-steering-llms/validation_generalization
   ```

   Then open `ABC_validation_walkthrough.ipynb` from the cloned folder (*File → Open notebook*, or browse to it under `/content`).

4. **Optional: unzip onto local disk for faster reads.** If you uploaded the zip itself:

   ```python
   !unzip -q "/content/drive/MyDrive/<path>/qwen3_8b_emotion_activations_vectors_ab1333f49024705c.zip" -d /content/run_ab1333
   ```

5. **Set `RUN_DIR`** in the configuration cell (§0.2), for example:

   ```python
   RUN_DIR = Path("/content/run_ab1333")                           # if you unzipped in step 4
   # or
   RUN_DIR = Path("/content/drive/MyDrive/<your folder>")          # if the unzipped folder is on Drive
   ```

6. **Run all cells** (*Runtime → Run all*). The install cell (§0.1) installs the same library versions the extraction notebook used, and only does so on Colab.
7. **Check the configuration printout.** It should say `BC_MODE: full | CUDA available: True`. If it says `skip`, the runtime has no GPU, so go back to step 2.
8. **Save the outputs before the session ends.** Colab deletes `/content` when it disconnects:

   ```python
   !cp -r outputs "/content/drive/MyDrive/<your folder>/validation_outputs"
   ```

**Expected time:** Part A takes under a minute. The first time Parts B and C load Qwen3-8B, the weights (roughly 16 GB) are downloaded from Hugging Face, which takes several minutes. Scoring the 115 prompts after that is quick.

### Option 2: laptop, Part A only

1. Create an environment with the Part A dependencies:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install numpy scipy scikit-learn matplotlib jupyter
   ```

   (The top-level `requirements.txt` covers the model libraries but not these.)

2. Unzip the archive to `emotion_vector_pipeline/output_drive/`, or set `RUN_DIR`.
3. Start Jupyter from inside this folder, open `ABC_validation_walkthrough.ipynb`, and choose *Run all*:

   ```bash
   cd validation_generalization
   jupyter lab
   ```

4. Part A runs in about 40 s. Every B/C cell prints `skipped: RUN_BC is False ...`. That is expected without a CUDA GPU.

### Option 3: laptop, code check for B and C

Use this only to confirm that the B/C code runs end to end after you change it. It does **not** produce results.

```bash
pip install torch "transformers>=4.51,<5" accelerate      # in addition to the Option 2 packages
cd validation_generalization
BC_MODE=dryrun jupyter lab
```

Then choose *Run all*. Qwen3-0.6B is downloaded the first time (about 1.5 GB). Outputs go to `outputs/BC_DRYRUN_code_check_only/`, and every figure and result line in that folder is labeled **"CODE CHECK ONLY: not results"**.

You can run the same check without opening Jupyter:

```bash
BC_MODE=dryrun jupyter nbconvert --to notebook --execute ABC_validation_walkthrough.ipynb \
  --output-dir outputs/BC_DRYRUN_code_check_only
```

---

## 5. What you get

All outputs go under `validation_generalization/outputs/`, which is git-ignored.

| Folder | Contents |
| --- | --- |
| `outputs/A/` | `summary.json` (all headline numbers), `validation_by_block.csv`, `validation_auroc_vs_null_block23.csv`, `test_lock.json`, and the figures: accuracy by block, AUROC by block, per-emotion AUROC against the null, the null histogram, and the test confusion matrix and heatmap |
| `outputs/BC/` | Part B scores and heatmap, Part C scores and line plots, and `run_info.json` (model revision, library versions, prompt hash, hook-test results) |
| `outputs/BC_DRYRUN_code_check_only/` | The same files from the code check. **Not results.** |

---

## 6. How to read the results

Each part ends with a **"final result"** cell that prints the headline numbers, followed by a **"what it means"** section. The last cell of the notebook prints an overall summary.

**Part A**
- **Chance levels:** chance top-1 accuracy is 1/14 ≈ 0.071, and chance AUROC is 0.5.
- **Comparison:** the real value is compared with a **label-shuffle null**. The labels on the training stories are shuffled, the vectors are rebuilt, and validation is rescored; this is repeated 500 times. A real value above the null's 95th percentile means the vectors do better than vectors built from random labels.
- **Block 23** is the main block, chosen in advance. The "best validation block" is reported alongside it.
- **The test split** is scored **once**, at block 23 and at the best validation block.

**Part B**
- **Hit rates:** for each scenario, the notebook checks whether the intended emotion ranks first (top-1) or in the top 3 out of 14. Chance is 0.07 for top-1 and 0.21 for top-3.
- **Mean rank:** the average rank of the intended emotion (1 is best, 7.5 is chance).
- **Watch for:** one emotion that wins almost every scenario. That points to a bias in the vectors rather than detection.

**Part C**
- **Spearman ρ** between the number X and each emotion's score: +1 means the score always rises with X, and 0 means no trend.
- **Verdict:** each line is compared with the expected direction from §C.1.
- **Grapes control:** read every ρ next to the grapes control's ρ. In the code check, even random vectors gave |ρ| up to 0.96 on some lines, the grapes line included. So a strong ρ counts as evidence only if it clearly exceeds the grapes control.

---

## 7. Rules and safeguards built into the notebooks

- **Settings fixed in advance:** block 23, seed 180 and 500 permutations were set before any result was seen. Do not tune them to the results.
- **Test lock:** the first time the test split is scored, `outputs/A/test_lock.json` records which blocks were used. A later run that would test different blocks stops with an error. Do not delete the lock file to get around it, because that would mean using the test set more than once.
- **Built-in checks:** the notebooks verify shapes, label order and split sizes, and they rebuild the vectors from scratch and compare them with the saved ones. They also check that the readout hook does not change the model's output. If any `assert` fails, stop and look into it rather than skipping the cell.
- **Numbers in the text:** the Part A "what it means" text quotes specific numbers, and the result cell checks that they still match the run. A warning there means the data or code changed since the text was written.

---

## 8. Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `FileNotFoundError: Missing .../story_activations.npz` | `RUN_DIR` does not point at the unzipped archive. Check that the two `.npz` files sit directly inside it, not in a nested subfolder. |
| `BC_MODE: skip` on Colab | The runtime has no GPU. Change the runtime type to T4 GPU and run again from the top. |
| `RuntimeError: BC_MODE='full' needs an NVIDIA CUDA GPU` | `BC_MODE=full` was forced on a machine without CUDA. Use `auto` (the default) or `dryrun`. |
| Error from `test_lock.json` | A rerun is trying to score the test split at different blocks than the first run. This is intended. Find out why the blocks changed instead of deleting the lock. |
| Out of GPU memory in Part B/C | Make sure §A.17 ("Free memory before loading a model") ran, or restart the runtime and run again. |
| `ModuleNotFoundError: sklearn` (or `scipy`) | Install the Option 2 packages into the environment Jupyter is using. |
| Assertion error on the model revision | Hugging Face resolved a different commit of Qwen3-8B. The notebook requires `b968826d…` so that the model matches the vectors. Do not remove the check. |

---

## 9. After running

1. Read each part's "what it means" section against your new numbers.
2. Copy `outputs/` somewhere durable, especially on Colab.
3. Small figures and CSV/JSON files may be committed once approved:

   ```bash
   git add -f validation_generalization/outputs/A/<file>
   ```

   Clear notebook outputs before committing a notebook. Never commit `.npz` files or the archive.
4. If you ran B/C for real, add the results to the "Results so far" section of [README.md](README.md), and log any AI help in [AI_USE.md](../AI_USE.md).
