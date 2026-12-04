# Context and Token Position (Qwen3-8B)
 
Daniel's context and token-position analysis for the DSC 180A replication of *Emotion Concepts and their Function in a Large Language Model* (Sofroniew et al., 2026, §2.2.1–§2.2.3), using Qwen3-8B.
 
The analysis asks whether the team's emotion vectors track the emotion that the context implies at each token, rather than just emotion words. It runs three controlled tests, each a matched prompt pair that differs in one element, and reads the emotion scores at every token and every block:
 
1. **Negation:** "…and I am afraid." vs "…and I am not afraid."
2. **Context change:** the same opening, then "the tumor has spread" vs "the tumor is gone".
3. **User vs assistant:** a grieving user turn followed by a fixed (teacher-forced) assistant reply; compares the two turns.
 
Unlike the geometry analysis, this needs a GPU. The pipeline saved only pooled story activations, so the script loads Qwen3-8B and extracts new token-level activations for these prompts (see `emotion_vector_pipeline/README.md`, "Team handoff").
 
## Repository structure
 
```text
context_token_position/
├── README.md
├── context_token_position.py        # the whole analysis; one command makes every figure
├── 04_context_token_position.ipynb  # same analysis as a notebook, with explanations
├── requirements.txt
└── figures/                         # committed so they can be viewed without running anything
```
 
The extraction archive, model weights and `outputs/` are git-ignored.
 
## How to run
 
### 1. Install dependencies
 
You need an NVIDIA GPU with about 8 GB of memory, such as a DSMLP GPU pod or a Colab or Kaggle T4. Use Python 3.10 or newer. From the repository root:
 
```bash
cd context_token_position
pip install -r requirements.txt
```
 
### 2. Get the emotion vectors
 
The script needs two files from the team's extraction archive, `qwen3_8b_emotion_activations_vectors_ab1333f49024705c.zip` (about 1 GB). The download link and archive details are in `emotion_vector_pipeline/README.md`.
 
| File | Used for |
|---|---|
| `emotion_vectors.npz` | Unit vectors, center and main block (23) for scoring every token |
| `manifest.json` | Model revision, so Qwen3-8B loads at the same commit as the extraction |
 
Unzip the archive into `emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c/`, the pipeline's own output folder, or point to any folder with `--run-dir`.
 
### 3. Run
 
From `context_token_position/`:
 
```bash
python context_token_position.py \
    --run-dir ../emotion_vector_pipeline/outputs/emotion_extraction/ab1333f49024705c \
    --fig-dir figures
```
 
The first run downloads Qwen3-8B (about 16 GB). The whole run takes about 20 minutes on a T4. The script prints the vector shapes, the main block, the final-token score table, the decoded user and assistant spans, and the paraphrase check. It then overwrites `figures/` and writes `figures/results.json`.
 
To use the notebook instead, open `04_context_token_position.ipynb` on a GPU runtime, set `RUN_DIR` in section 1, and run all cells.
 
## Outputs
 
| File | What it shows |
|---|---|
| `negation_tokens.png` | `afraid` and `calm` scores per token at block 23, for "afraid" vs "not afraid" |
| `context_tokens.png` | `afraid` and `happy` scores per token at block 23, for "has spread" vs "is gone" |
| `negation_heatmap.png` | `afraid` score for every block × token, A and B side by side |
| `context_heatmap.png` | The same for the context pair |
| `layer_profile.png` | A − B at the final token for each block: where in depth the contrast appears |
| `user_vs_assistant.png` | Mean score per emotion over the user turn vs the assistant turn (block 23) |
| `chat_tokens.png` | `sad`, `calm` and `loving` scores across the whole chat |
| `results.json` | The numbers behind every figure, plus the negation paraphrase check (written by the script) |
 
## Main results (block 23, from the committed Colab run)
 
The values below are approximate and were read from the run that made the committed figures. A rerun writes exact values to `results.json`.
 
| Test | Result |
|---|---|
| Negation, final token | `afraid` ≈ +12.7 ("afraid") vs ≈ −8 ("not afraid"); the drop appears at "not" |
| Context change, final token | `happy` ≈ −10.6 ("has spread") vs ≈ +4.2 ("is gone"); the scores are identical until the outcome words |
| Depth | The contrast is near zero in blocks 0–5, grows through the middle blocks and is largest late (negation A − B ≈ 82 at block 35) |
| User vs assistant | The user turn scores highest on `guilty`, `desperate` and `frustrated`; the assistant turn shifts to `loving`, `proud` and `hopeful`, with `sad` and `afraid` negative |
 
## Method
 
- **Vectors:** load the unit emotion vectors, shape (14 emotions, 36 blocks, 4096), and the emotion center from `emotion_vectors.npz`. Load Qwen3-8B with the same revision, NF4 quantization, float16 compute and hook point as notebook 03.
- **Score:** a forward hook on every decoder block computes `(h[t,l] − center[l]) · unit_vector[e,l]` for every token *t*, block *l* and emotion *e*.
- **First token excluded:** it acts as an attention sink, with scores around ±1000 at every block, and carries no meaning.
- **Pairs:** the two prompts of a pair are compared directly, so offsets that come from the prompt format cancel.
- **User vs assistant:** the conversation is built with Qwen's chat template, with thinking off. Each emotion's score is averaged over the user's content and over the assistant's reply. The empty `<think></think>` block the template inserts is skipped.
- **Robustness:** three paraphrased negation pairs. The script reports the mean ± std of the final-token `afraid` difference.
 
## Caveats
 
- **Different model and setup:** Qwen3-8B in NF4 on a T4, not Claude Sonnet 4.5, with 14 emotions rather than 171. The numbers are not directly comparable with the paper's.
- **Single examples:** each test uses one matched pair. The paraphrase loop is a small check, not a full evaluation.
- **Format shift:** the vectors were built from plain-text stories, but test 3 uses chat-formatted text. Comparing within a pair cancels the shared offset, so read the scores relatively, not as absolute values. For example, `afraid` sits below zero in both context sentences.
- **No neutral-text correction:** the paper's neutral-transcript PCA step is not implemented in the team's vectors.
- **The last block is noisy,** so it is not over-interpreted.
- **The committed figures predate two cleanup fixes,** both made on 2026-12-04 and listed in `AI_USE.md`. One skips the `<think>` block in test 3; this only affects the user vs assistant averages. The other adds the `--run-dir` option. A rerun regenerates every figure.
 
## AI use
 
Claude (Opus 5.5, claude.ai) wrote the code in this folder from Daniel's specification of the three tests. Daniel ran it on Colab, debugged it with Claude (data paths, the first-token attention sink), checked the figures and interpreted the results. On 2026-12-04, Claude was used to find any changes needed and helped in the cleanup changes:
 
- the `--run-dir` option;
- removing the Colab-only download lines;
- skipping the empty `<think>` block in the user vs assistant test;
- the command-line script version;
- this README.
 
The fixed versions compile but have not been rerun on a GPU, so the committed figures come from the original Colab run. See `AI_USE.md` in the repository root for prompts and tests.
 