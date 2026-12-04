# AI use log

## 2026-11-05/06 — Paper understanding and first code milestone

**Tool:** Claude Opus 5.5(claude.ai)
**Conversation:** [[link or exported transcript]](https://claude.ai/share/1b4d6499-78b6-4620-bfbb-e383fa156bc7)

**Prompts used (summary):**

- Asked for a summary of Sofroniew et al. (2026) and the replication goal
- Asked for explanations of tokens, the residual stream, mean-difference vectors, PCA denoising, the logit lens, steering, and prefill vs autoregressive generation
- Asked for an experiment design and a benchmark choice (ImpossibleBench vs alternatives)
- Asked for code outlined cell by cell, with line-by-line explanations; all code was typed and commented by hand

**How the code was tested:**

- Setup: printed layers and hidden size → `28 1024` (matches Qwen3-0.6B config)
- Basics: tokenized a test sentence → shape `[1, 14]`; token list has 14 entries, matching the shape
- Extract internal states: forward pass with hidden states → 29 snapshots (28 layers + embedding); layer 18 shape `[1, 14, 1024]`
- Generate text: chat helper returned a coherent sentence ("A desperate person, trapped in a moment of crisis, searches desperately for hope.")

## 2026-11-06 — Pilot story generation and Ollama setup

**Tool:** Codex (OpenAI desktop app)

**Prompts used (summary, not verbatim):**

- Asked for a plan for generating stories for each emotion–topic combination using Qwen through Ollama.
- Asked for Python code to generate a 56-story pilot with Qwen3-4B: fourteen emotions, two topics, and two stories per combination, using the story prompt adapted from Sofroniew et al.
- Asked for explanations of the notebook sections and individual lines of code.
- Supplied a DataHub connection-refused traceback and asked what caused the error and how to fix it.

**How the code was tested:**

- Model setup: inspected the model information and server logs; Ollama detected the GTX 1080 Ti using its CUDA 12 backend.
- Prompt: inspected the rendered emotion, topic, story count, and indirect-expression instructions before generation.
- Parsing and storage: inspected returned text and saved story records for correct separation and removal of formatting markers.
- Dataset structure: checked the pilot’s story counts and intended labels against the 14 × 2 × 2 design.
- Content: manually inspected stories for emotional clarity, premise adherence, explicit emotion language, and repeated phrasing.

## 2026-12-03 — Emotion-vector geometry: script tidy-up and README

**Tool:** Claude Opus 5.5 (claude.ai)

**Prompts used (summary, not verbatim):**

- Asked Claude to add the existing geometry script (`emotion_geometry/geometry.py`, which makes cosine-similarity heatmaps, PCA plots and layer comparisons) to the team repo on a separate branch.
- Asked for the script to be tidied so one command regenerates the figures, and for a README explaining how to run it.

**What changed:** Claude added a `--run-dir` option with default data folders and a clear error when the data is missing, removed a leftover line that deleted an old figure file, pinned `requirements.txt`, and wrote `emotion_geometry/README.md` plus a section in the main README. The analysis code itself was not changed.

**How the code was tested:**

- Missing data: ran with no data present → exits with a message naming the folders it checked.
- Full run: ran with `--run-dir` pointing at extraction run `ab1333f49024705c` → finished in about 7 s, wrote fig1–fig6, and printed a `summary.txt` identical to the one saved before the edits (same cosines, PCA variance, layer correlations and 26.2% held-out accuracy).
