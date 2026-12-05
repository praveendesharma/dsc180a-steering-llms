# AI use log

## 2026-11-05/06 — Paper understanding and first code milestone (Member 5: Mohak)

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

## 2026-11-06 — Pilot story generation and Ollama setup (Member 1: Praveen)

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

## 2026-11-15/16 — Full story dataset and emotion vector extraction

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

## 2026-12-04 — Emotion vector pipeline cleanup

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


## 2026-11-17: Validation and generalization (Member 2, Flavia): Claude Code

**Tool:** Claude Code (Claude Opus 5.5) in the VS Code extension, working in this repo on branch `flavia/validation-generalization`.

**Prompts used (summary):** Flavia gave a written spec. It covered reading notebook 03 and copying its conventions, then implementing Part A (held-out stories, a label-permutation null and a single test evaluation) and Parts B/C (implicit and numerical prompt probes for Colab). Flavia fixed the method (score formulas, splits, null design, readout position, prompt format). She asked for draft prompts to review, a CPU dry run, tests before any results, and no fabricated numbers.

**What Claude Code wrote (all of it, not typed by hand):**

- `.gitignore`: outputs/, *.npz, output_drive/, __pycache__/, .ipynb_checkpoints/, .venv/.
- `validation_generalization/A_heldout_stories.ipynb`: all code and markdown. This covers loading and checks, unit checks, metrics, the permutation null, figures, the test evaluation and the summary file.
  - Implementation details Claude chose: the best-block tie-break rule, the tie-aware vectorized AUROC for the null loop, `test_lock.json`, population SD for the z-scores, and the plot styling.
- `validation_generalization/BC_prompt_probes_colab.ipynb`: all code and markdown.
  - The install and model-loading cells are copied from notebook 03.
  - Claude also wrote the forbidden-term checker, prompt building, the readout hook, the hook tests, the neutral baseline, the B and C scoring, plots, the run record, and the DRY_RUN mode (Qwen3-0.6B on CPU with random vectors).
- `validation_generalization/prompts.json`: **draft** prompts for Flavia to review.
  - 35 Part B scenarios, 20 neutral prompts, and the X values for the 6 Part C templates. Flavia specified which C templates to include.
  - Extra forbidden terms beyond the dataset manifest.
  - The Tylenol, missing-dog and runway wording is adapted from the paper, not quoted verbatim.
- `validation_generalization/README.md` and this entry.

**How the code was tested (all run locally on 2026-11-17; details in `validation_generalization/README.md`):**

- **Archive checks:** keys, shapes, label order and layer order are read from the files. Story order matches `stories.jsonl`. Split sizes and topics per split are as designed.
- **Vector rebuild:** vectors rebuilt from the training rows with notebook 03's recipe match the saved `emotion_means`, `center`, `raw_vectors` and `unit_vectors` (max abs diff 0).
- **Scoring checks:**
  - A synthetic orientation test passes.
  - Score shape and a spot check against an explicit dot product pass.
  - The fast AUROC equals sklearn, both on a synthetic case with ties and on all real validation columns.
  - The null code path with unshuffled labels reproduces the real metrics.
- **Training sanity (in-sample):** top-1 is 0.463 at block 23, well above chance (0.071).
- **Bug caught by tests:** the first null run tripped an assertion on tied scores, so the AUROC was rewritten to use average ranks.
- **B/C dry run** (Qwen3-0.6B on CPU, random vectors; code check only):
  - The forbidden-term check passes on all 115 texts.
  - The chat-template ending and last token are verified.
  - The hook returns shape (1024,). Logits are unchanged with the hook attached and after removal (max diff 0.0). The hooked state equals `hidden_states[24]`.
  - Passes under transformers 4.57.6 and 5.20.0.
  - A failed hook-removal assertion under 5.20.0 showed that the library adds its own capture hook. The test now checks for our own hook id instead.
- **Not run:** Parts B/C on Qwen3-8B, which needs a CUDA GPU (Colab).

**Human review still needed:** Flavia reviews `prompts.json`, approves which figures get committed, and checks the Part A interpretation.

### 2026-11-17 (later): combined walkthrough notebook (Claude Code)

**What Claude Code wrote:**
- `validation_generalization/ABC_validation_walkthrough.ipynb` puts Parts A, B and C in one notebook. The code cells are the same as in the two separate notebooks.
- New in this notebook:
  - a "what / why" explanation before every code cell;
  - a result cell and a "what it means" section for each part, plus a final summary;
  - a `BC_MODE` switch: B/C run on a CUDA GPU, are skipped without one, or run as a CPU code check;
  - a Part C check of expected directions (the paper's directions for its templates; Claude Code's proposals for ours);
  - a check that the Part A numbers quoted in the text still match the run.
- It also updated the folder README.

**How it was tested (locally):**
- **Default run (no CUDA):** all 80 cells run, and the 15 B/C cells print "skipped".
- **Code-check run** (Qwen3-0.6B, random vectors): every cell runs. Part A reproduces the earlier numbers, and its documented-number check passes.
- **Finding:** in the code-check run, random vectors still earned "supported" on 3 of 11 Part C expectations. The notebook text now says so.
- **Not run:** Parts B and C on Qwen3-8B (no CUDA GPU here).


## 2026-12-03 — Emotion-vector geometry: script tidy-up and README (Member 3, Jason)

**Tool:** Claude Opus 5.5 (claude.ai)

**Prompts used (summary, not verbatim):**

- Asked Claude to add the existing geometry script (`emotion_geometry/geometry.py`, which makes cosine-similarity heatmaps, PCA plots and layer comparisons) to the team repo on a separate branch.
- Asked for the script to be tidied so one command regenerates the figures, and for a README explaining how to run it.

**What changed:** Claude added a `--run-dir` option with default data folders and a clear error when the data is missing, removed a leftover line that deleted an old figure file, pinned `requirements.txt`, and wrote `emotion_geometry/README.md` plus a section in the main README. The analysis code itself was not changed.

**How the code was tested:**

- Missing data: ran with no data present → exits with a message naming the folders it checked.
- Full run: ran with `--run-dir` pointing at extraction run `ab1333f49024705c` → finished in about 7 s, wrote fig1–fig6, and printed a `summary.txt` identical to the one saved before the edits (same cosines, PCA variance, layer correlations and 26.2% held-out accuracy).


## 2026-11-16 — Repo reorganization after code checkpoint feedback (Member 5: Mohak)

**Tool:** Claude Code (Claude Opus 5.5, terminal)

**Prompts used (summary, not verbatim):**

- Shared the TA's checkpoint feedback (2/4: README missing setup, data, and run steps; no folder structure) and asked what was expected.
- Asked Claude Code to add a `.gitignore`, fill in the README from what is already in the repo, organize the code into folders, log the work here, and commit each step separately under my name.
- Asked what the difference between `src/` and `notebooks/` is and how to organize them.

**What AI produced vs. what we wrote:**

- Claude Code wrote `.gitignore` and this entry, created `results/`, and rewrote `README.md` using information from the old README, `requirements.txt`, and `emotion_vector_pipeline/README.md`.
- Claude Code moved `playground.ipynb` to `notebooks/` and moved our existing model-loading and `chat()` code into `src/model.py`. Our original comments were kept. The only logic change: `chat()` now takes `model` and `tok` as arguments instead of reading globals, and uses `model.device`.
- Claude Code did not change `emotion_vector_pipeline/` or `archive/`.

**How the changes were tested:**

- Notebook after the move: re-ran `notebooks/playground.ipynb` top to bottom from `notebooks/` → `28 1024`, `torch.Size([1, 14])`, `29`, `torch.Size([1, 14, 1024])`, and the same greedy-decoded sentence as on 2026-11-06 ("A desperate person, trapped in a moment of crisis, searches desperately for hope.").
- `.gitignore`: `git ls-files -ci --exclude-standard` → no tracked files ignored. `git check-ignore` → extracted JSONL files, `outputs/`, `.npz` files and the Drive archive are ignored; the committed dataset ZIP, `archive/data/` and `results/` are not.
- README data steps: ran the unzip and copy commands on a copy of the dataset ZIP → `data/emotion_stories_qwen_full1120.jsonl` has 1,120 lines, matching the dataset size.

## 2026-11-17 — Causal steering (task 5) and rank-1 LoRA extension

**Tool:** Claude Code (Claude Opus 5.5, terminal). Inside the experiment, Claude Opus 5.5 (`claude-opus-5-5`, Anthropic API) is the judge that scores steered replies.
**Conversation:** Claude Code session, local transcript (no share link)

**Prompts used (summary, not verbatim):**

- Shared the team task table (task 5: add vectors during generation; compare baseline and steered outputs at several strengths; deliverable: a dose-response plot and matched examples) and the mentor's note "Use LoRA to filter neurons. Control and steer."
- Asked Claude Code to check `ai-coding-policy.md`, then write and run the steering code on a cheap Brev GPU instead of Colab.
- Asked for an LLM judge that scores how desperate a reply sounds from 0 to 100, with an unsteered reply fixed at 50, at strengths 0.5, 1 and 1.5.
- Asked Claude Code to start the LoRA extension in parallel.
- After the first results, asked to replace the 0–100 judge score with a point-based checklist (yes/no checks worth fixed points) so the score depends less on the LLM's own judgment, and asked about setting temperature to 0 (Claude Opus 5.5 does not accept it, so each reply is judged 3 times with a majority vote instead).

**What AI produced vs. what we wrote:**

- Claude Code wrote `src/steering.py`, `src/lora.py`, `src/judge.py`, `notebooks/steering.ipynb`, `notebooks/steering_sweep.ipynb`, `notebooks/lora.ipynb`, `notebooks/lora_compare.py`, `notebooks/judge.ipynb` and `requirements-gpu.txt`. It ran them on a Brev RTX A4000 and wrote this entry and the README update.
- Mohak chose the experiment design: Brev instead of Colab, a point-based checklist for the judge, the strengths, and the LoRA extension from the mentor's note. The first judge version (a single 0–100 score against a baseline fixed at 50) was replaced by the checklist and its scores deleted.
- The steering code loads Qwen3-8B with the same revision, NF4 settings and hook location as Praveen's `03_extract_emotion_vectors.ipynb`, so the vectors match the model.
- The judge is part of the method. The report's methods section must say that Claude Opus 5.5 answered the checklist for every reply.

**How the code was tested:**

- Model setup: 36 blocks, hidden size 4,096, 5.55 GiB on the GPU → matches Qwen3-8B in 4-bit. Extraction manifest revision equals the pinned `b968826d…` → passed.
- Vector: `desperate` at block 23 → shape `[4096]`, norm 1.0.
- Residual size at block 23 over 3,580 tokens from 28 validation stories → mean 198.0. First tokens average 11,737.6, so they are excluded from the mean.
- Steering check 1: strength 0 → reply identical to the run with no hook → passed (re-checked in the sweep).
- Steering check 2: strength 0.5 should add 0.5 × 198.0 = 99.02 per token → measured 99.01–99.15 → passed.
- Checklist judge on three hand-written replies, majority of 3 votes (desperation / coherence / repeated word pairs): calm 0 / 100 / 0%, desperate 80 / 100 / 6%, "please please can't…" 60 / 0 / 33% → ranks as expected and flags gibberish.
- Judge agreement: all 3 votes match on 98.6% of the 1,200 check answers (120 replies × 10 checks).
- Control: a second unsteered reply with a different seed → desperation 0, coherence 100, the same as the matched unsteered replies.
- LoRA: trainable parameters 16,384 (= 12,288 + 4,096) → matches rank 1 on one `down_proj`. Adapter scale ×0 → reply identical to the model with the adapter off (assert passed). Validation loss on held-out stories: desperate 1.467 → 1.276; calm 1.619 → 1.389.
- Cosine baseline: 2,000 random directions vs. the desperate vector → std 0.0154 (expected 1/64 ≈ 0.0156).

## 2026-11-17 (later) — Held-out test, dataset prompts, layer sweep, Qwen3-0.6B

**Tool:** Claude Code (Claude Opus 5.5, terminal). Claude Opus 5.5 is again the checklist judge.
**Conversation:** same Claude Code session as the entry above

**Prompts used (summary, not verbatim):**

- Asked for a proof test that uses Praveen's dataset rather than only made-up everyday prompts.
- Asked for the block-23 choice to be justified with the paper's reasoning and with our own data.
- Pointed out that the playground used Qwen3-0.6B and asked for the same evaluation, including LoRA, on it.

**What AI produced vs. what we wrote:**

- Claude Code wrote `src/extract.py`, extended `src/steering.py` (Qwen3-0.6B loader) and `src/judge.py` (shared voting helpers), and wrote `notebooks/steering_dataset.ipynb`, `notebooks/qwen0p6b.ipynb`, `notebooks/probe_layers.ipynb` and `notebooks/judge_more.ipynb`. It ran them on a Brev RTX A4000 and judged the outputs.
- Mohak chose what to test: the dataset's own topics as prompts, a data-based check of the layer, and the Qwen3-0.6B comparison.
- The Qwen3-0.6B vectors follow notebook 03's recipe (Praveen's), rebuilt for the smaller model.

**How the code was tested:**

- Qwen3-0.6B model: 28 blocks, hidden size 1,024, MLP 3,072 → matches its config. Activations shape `(1120, 28, 1024)`; all 14 × 28 vectors have norm 1 and average to zero across emotions (asserts passed).
- Qwen3-0.6B steering checks: strength 0 reproduces the no-hook reply (passed); strength 0.5 should add 0.5 × 119.1 = 59.55 per token → measured 59.53–59.56 (passed).
- Qwen3-8B topic sweep: strength 0 reproduces the no-hook reply (passed). Residual size at block 23 = 198.0, the same as in `steering.ipynb`.
- Held-out test: 336 held-out stories (24 per emotion), chance 7.1% → Qwen3-8B 26.2% at block 23, Qwen3-0.6B 23.5% at block 18.
- Qwen3-0.6B LoRA: trainable parameters 4,096 (= 3,072 + 1,024); adapter ×0 reproduces the adapter-off reply (assert passed).
- Judge: all 3 votes agree on 98.1% of check answers across runs. The first run stopped at 250 of 420 layer-sweep calls because the Anthropic API credit balance ran out ("credit balance is too low"). After a top-up, re-running `judge_more.ipynb` skipped the saved votes and finished the remaining 170 → 420/420 votes.
- `results/probe/layer_accuracy.png` was redrawn from `layer_accuracy.csv` after a label-overlap fix in the plot code (same numbers).

## 2026-11-18 — The paper's own §6.8 measure (log-probability of the emotion word)

**Tool:** Claude Code (Claude Opus 5.5, terminal). No LLM judge is used in this experiment.
**Conversation:** same Claude Code session as the entries above

**Prompts used (summary, not verbatim):**

- Asked whether the paper disclosed how §6.8 measured steering. Claude Code read the arXiv PDF and HTML (2604.07729). §6.8 steers at strength 0.5 at one mid-late layer, only on the Assistant turn up to a pre-filled "He feels" / "I feel". It measures the change in log-probability of the matching emotion word (Figs 52-53) and shows sampled completions (Tables 6-8). It uses no judge.
- Asked to run the paper's original measure as well as our checklist judge, so the steering section reports both.

**What AI produced vs. what we wrote:**

- Claude Code wrote `src/logprob.py` (pre-filled prompt, a hook that pushes only the assistant-turn positions, word log-probabilities, seeded sampling), `notebooks/paper_logprob.ipynb` and `scripts/run_paper_logprob_brev.sh` (one command: create a Brev GPU, set it up, run the notebook, copy results back, delete the GPU).
- Mohak chose to replicate the paper's metric next to the judge. The prompts, the strength convention, the steered positions and the measure follow the paper's §6.8. The vectors, block 23 and the residual size 198 are the same as in `steering.ipynb`.
- `src/steering.py` is unchanged; the new hook is separate because §6.8 pushes only the assistant turn, while our generation runs push every token.

**How the code was tested** (laptop, Qwen3-0.6B at block 18 with its own vectors; the Qwen3-8B run is pending):

- Steered span: decodes to `<|im_start|>assistant\n<think>\n\n</think>\n\nHe feels` (positions 10-18 of 19). The user turn tokenizes the same on its own (assert passed).
- Strength 0 → log-probs of all 14 words identical to a run with no hook (assert passed); all values finite.
- Push size at the block output: 0.0 at the 10 user-turn positions; 59.5-59.6 at the 9 assistant positions against a 0.5 × 119.1 = 59.55 target (assert passed).
- Word log-probs: all 14 emotion words are single tokens in Qwen's tokenizer. For multi-token words, the summed log-prob matched step-by-step decoding ("heartbroken" 2 tokens: −10.159 both ways; "discombobulated" 4 tokens: −19.236 both ways).
- Generation: the push is applied on the prompt pass only (1 pushed pass, 11 decoding steps left alone). The same seed gives the same sample.
- `matching_summary` on a hand-made 2×2 matrix → mean own-word change 1.5, others −0.25, own word top for 2 of 2 (expected values).
- Full notebook run with `PAPER_LOGPROB_SMOKE=1` (outputs in gitignored `notebooks/outputs/`): own word +2.65 vs. other words −4.07 ("He feels"), +3.70 vs. −3.48 ("I feel"); own word gained the most for 10 and 9 of 14 vectors. The three figures were checked by eye for overlaps and clipping and fixed.
- Brev script: `bash -n` passes. `DRY_RUN=1` staged a 4.0 MB copy with no `.env`, checked the job script's syntax, and listed the instance types without creating anything.

## 2026-12-03 — LoRA as the steering mechanism (steering baked into adapter weights)

**Tool:** Claude Code (Claude Opus 5.5, terminal), with a background Claude Code agent for the code. No LLM judge is used in this experiment.
**Conversation:** Claude Code session, local transcript (no share link)

**Prompts used (summary, not verbatim):**

- Asked Claude Code to continue the LoRA work for the paper's steering part: replace inference-time vector addition with a LoRA adapter that carries the steering in its weights, and compare the two.
- Asked for the Qwen3-8B run to start in parallel on a rented GPU, and to use a faster GPU (H100) to finish sooner.
- Asked how the LoRA results compare with our earlier inference-time steering, and asked Claude Code to write this log entry and open the pull request.

**What AI produced vs. what we wrote:**

- Claude Code chose the method: B fixed to residual size × emotion vector, A fit by ridge regression so A·x ≈ 1 on every token, plus an assistant-turn filter and a filter learned by gradient on KL to the vector-steered model. It also suggested reporting the result as an equivalence/deployment result rather than a new effect, since fixing B to the vector matches vector addition by construction.
- Claude Code wrote `src/lora_steer.py`, `notebooks/lora_steering.ipynb`, `scripts/run_lora_steering_brev.sh` and `results/lora_steering/RESULTS.md`. It ran the notebook on Qwen3-0.6B (laptop, MPS) and on Qwen3-8B (Brev H100), and wrote this entry.
- Mohak chose the experiment (LoRA in place of vector addition) and the 8B GPU run.
- The new code reuses `src.steering`, `src.logprob`, `src.extract`, `src.judge.repetition_rate` and `src.lora` unchanged.

**How the code was tested:**

- Model setup (0.6B): 28 blocks, hidden size 1,024, MLP 3,072; revision c1899de… matches the 0.6B vectors; residual size at block 18 = 119.1, the same as `qwen0p6b.ipynb`; all 14 vectors have norm 1 (assert).
- Adapter at strength 0: logits identical to the model without the adapter (torch.equal assert).
- Push at strength 0.5: the adapter's push has cosine 0.9999 with the vector's from position 1 on (assert > 0.99), and 0.19 of the push at the first token (attention sink).
- Filter on 27,993 held-out test-story tokens (0.6B): A·x = 0.998 ± 0.023 (target 1); assistant-turn filter 0.021 on the user turn and 0.998 on the assistant turn (targets 0 and 1).
- One-pass log-probs vs. `src.logprob.word_logprobs`: max |diff| 0.0000 (assert). The assistant-turn vector arm reproduces the 2026-11-18 `paper_logprob` smoke numbers exactly (+2.65 / −4.07, 10 of 14).
- A smoke pass caught one bug (a variable used before it was defined), fixed before the full runs. Full 0.6B run: exit 0.
- Qwen3-8B on a Brev H100 (same notebook, `LORA_STEER_MODEL=8b`): A·x = 0.992 ± 0.020 on held-out test stories; the executed notebook has no error outputs. The first launch stopped on a Brev rate limit before the notebook started; the instance was kept and the run repeated.
- Merge into `down_proj`: 0.6B gives a plain Linear with 0 hooks, max |log-prob change| vs. the adapter 0.105 (bf16 rounding); 8B gives `Linear4bit` with 0 hooks, max |log-prob change| 0.294 (NF4 rounding), and the same sampled reply as the adapter.

## 2026-12-03 — Draft of the causal steering report section

**Tool:** Claude Code (Claude Opus 5.5, terminal)
**Conversation:** same Claude Code session as the entry above

**Prompts used (summary, not verbatim):**

- Asked Claude Code to draft my section of the Q1 final report (causal steering and the LoRA extension) from our results files and my presentation script, so I could rewrite it, and to put the draft in the team's report doc.

**What AI produced vs. what we wrote:**

- Claude Code drafted the prose and the dose-response table for the causal steering section and the LoRA paragraph.
- Mohak rewrote the draft in his own words and decided what to keep. The draft reports that blocks 17 and 23 tie within their confidence intervals and that everyday prompts steer more weakly than dataset topics.

**How the text was checked:**

- Every number in the draft was taken from a results file: dose-response and control → `results/steering/summary_all_runs.csv`; layer sweep → `results/steering/layer_sweep_desperate.csv`; held-out vs. training topics (46.7 vs. 38.6) → `notebooks/judge_more.ipynb` output; Nov 17 LoRA → `results/lora/*.json` and `adapter_comparison.txt`; log-prob smoke test → `notebooks/outputs/paper_logprob_smoke/summary.txt`; LoRA steering → `results/lora_steering/qwen3_8b/summary.txt` and `results/lora_steering/qwen3_0p6b/summary.txt`.
