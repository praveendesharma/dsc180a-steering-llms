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

## 2026-11-16 — Repo reorganization after code checkpoint feedback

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
