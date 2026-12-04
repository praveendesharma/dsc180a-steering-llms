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

## 2026-11-15/16 — Full story dataset and emotion vector extraction (Praveen)

**Tool:** ChatGPT / OpenAI Codex

**Prompts used (summary, not verbatim):**

- Asked how to scale the pilot to Qwen3-8B and generate four stories for each of 14 emotions across 20 topics.
- Asked for help diagnosing slow generation and request timeouts on DataHub and moving the workflow to Colab.
- Asked for an activation extraction notebook and explanations of residual-stream hooks, token pooling, and mean-centered emotion vectors.

**What AI contributed:**

- Helped adapt the story generation workflow for Qwen3-8B on Colab and troubleshoot generation failures.
- Drafted the activation extraction notebook, including code to capture decoder-block outputs, pool story activations, and construct emotion vectors.

**How the code was tested:**

- Ran the generation notebook on Colab and checked that the final dataset contained 1,120 stories across 14 emotions and 20 topics.
- Checked the topic-based split counts of 784 training, 168 validation, and 168 test stories.
- Ran activation extraction and vector construction on Colab. The notebook built vectors from training stories and exported pooled story activations and raw and unit-normalized emotion vectors.

**Human review and edits:** I reviewed the AI-generated code and checked the outputs as I developed the pipeline. I made edits on several occasions across all three notebooks for story generation, manual inspection, and activation extraction. I also manually spot-checked a subset of the generated stories to see whether they conveyed the intended emotion indirectly.

## 2026-11-17/19: Context and token position (Member 4, Daniel)

**Tool:** Claude Opus 5.5 (claude.ai)
**Conversations:** "Splitting emotion-vector project work" and "Steering LLMs curriculum" [[share link]]

**Prompts used (summary, not verbatim):**

- Shared the team's work split and asked how to approach Part 4 (paper §2.2.1–2.2.3: negation, context changes, user vs. assistant emotion).
- Asked for a summary of what the paper did in §2.2.1–2.2.3 and how to adapt it to Qwen3-8B (which token plays the role of the paper's "assistant colon"; thinking mode off).
- Asked for a notebook that loads Praveen's emotion vectors (`emotion_vectors.npz`, `manifest.json`) with notebook 03's settings (Qwen3-8B revision, NF4, hook point, centering) and runs the three controlled prompt pairs.
- Pasted Colab errors and figures and asked what caused them and how to fix them.
- Asked for help interpreting the figures and turning the numbers into slide bullets.

**What Claude wrote (not typed by hand):**

- `04_context_token_position.ipynb`: all code and markdown.
  - Copied from notebook 03: model loading, quantization settings and the score formula `(h - center) · unit_vector`.
  - Written by Claude: the per-block forward hook that scores every token, the plotting functions (token trajectories, token × block heatmaps, layer profile, user vs. assistant bars), the chat-template span finder, and the paraphrase robustness loop.
  - Prompt pairs: drafted by Claude; I reviewed and kept them.

**How the code was tested (run on Colab, T4 GPU):**

- Vector file: the notebook asserts that the number of model blocks equals the block dimension of `unit_vectors` and prints the emotion count, vector shape, main block (23) and model revision.
- Sanity check from the design: in the context pair, both prompts are identical until the outcome words, so their scores must match token by token until then. They did, and split only at "spread"/"gone".
- Span check: printed the decoded user and assistant spans to confirm the right tokens were averaged.
- **Bug found by inspecting output:** the first token scored about ±1000 at every block and washed out the heatmap colour scale. This is the known attention-sink effect, so the first token is set to NaN and the colour scale uses `np.nanmax`. Final-token and span averages did not use token 0, so those numbers were unaffected.
- Colab setup: fixed the data path so it pointed to the uploaded vector files.
- **Not run:** the §8 paraphrase robustness loop was not part of the reported results.

## 2026-12-04: Part 4 cleanup for the final repo (Claude Opus 5.5, claude.ai)

**Prompts used (summary):**

- Exported Colab Notebook and asked Claude to check for any mistakes or necessary changes before submission
- Asked Claude on how to fix the errors to the notebook, write the README section, and this entry.

**What changed:**

- Data path: replaced the hard-coded Colab path (`Path('/')`) with `outputs/emotion_extraction/ab1333f49024705c`, or `--run-dir` in the script.
- Removed the Colab-only zip and download lines, so the code runs outside Colab.
- User vs. assistant test: skips the empty `<think>…</think>` block that Qwen3's chat template inserts before the assistant reply, so only the reply is averaged.
- Fixed a duplicated assignment (`S = S = ...`) and corrected the heatmap description (A and B side by side, not A − B).
- Added `context_token_position.py`, a command-line version of the same analysis that saves figures without a display and writes the numbers to `results.json`.

**How the code was tested:**

- Both files compile (Python syntax check). Each notebook code cell parses.
- **Not run:** the fixed versions have not yet been run on Qwen3-8B. No GPU was available (Colab returned "no backend with GPU available"). The committed figures come from the 2026-11-18 Colab run.

**Human review:** I chose the experiments, ran the notebook on Colab, checked the figures and wrote the interpretation for the presentation and report.

## 2026-12-04 — Emotion vector pipeline cleanup (Praveen)

**Tool:** ChatGPT / OpenAI Codex

**Prompts used (summary, not verbatim):**

- Asked how the original paper manually inspected generated stories and how to simplify our inspection notebook.
- Asked for a review of the final pipeline and for the project overview, emotion vector pipeline documentation, and Daniel's analysis instructions to be combined in the root README.
- Asked to combine the AI use disclosures in this file.

**What AI contributed:**

- Suggested a qualitative inspection workflow that displays sampled stories alongside their intended emotions and topics.
- Revised the root README to reflect the current notebooks, explain how to access the shared data and extraction outputs, and incorporate Daniel's reproduction instructions.
- Drafted my disclosure entries and added them to the existing AI use log.

**How the changes were checked:**

- Compared the README instructions with the current notebooks and verified the root README's relative links and section anchors.
