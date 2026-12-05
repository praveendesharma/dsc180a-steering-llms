# LoRA as the steering mechanism: results

The steering in `src/steering.py` adds an emotion vector to the residual stream with a hook at one block. Here the same push is put into the weights of a rank-1 LoRA on that block's `down_proj` (`src/lora_steer.py`). The two are compared head to head in `notebooks/lora_steering.ipynb`.

| What | Status |
|---|---|
| Qwen3-0.6B, block 18, desperate and calm (plus all 14 vectors for the §6.8 matrix) | **Measured** on 2026-12-03, M2 Pro (MPS, bf16), ~10 min. Outputs in `qwen3_0p6b/` |
| Qwen3-8B, block 23 (NF4, pinned revision) | **Measured** on 2026-12-03, Brev H100 PCIe (CUDA), ~9 min, same notebook with `LORA_STEER_MODEL=8b`. Outputs in `qwen3_8b/`; summary in the Qwen3-8B section below |
| Claude checklist judge on the new generations | **Not run** (no API calls in this task) |
| Learned A with B also trained | **Not run** |
| Generations for the other 12 emotions | **Not run** |

Every number in the Qwen3-0.6B sections comes from `qwen3_0p6b/*.json`; the Qwen3-8B section comes from `qwen3_8b/*.json` and `qwen3_8b/summary.txt`.

## Method, and why this design

The adapter adds B·(A·x) after block L, where x is that block's 3,072 MLP neuron values for one token.
- **B is fixed** at the residual size times the unit emotion vector (119.1 × v at block 18).
- **A is fit** so that A·x ≈ 1 on every token.

The adapter then adds about 119.1 × v per token, the same as `steer(..., strength=1)`. The adapter's scale *is* the steering strength: scale 0.5 pushes like strength 0.5.

This is **distillation from the vector-steered model's hidden states**. The adapter writes to the same place the hook adds the vector, so matching the block's output on every token matches the whole steered model. With B fixed, the loss Σ_t ‖B·(A·x_t) − norm·v‖² equals norm² · Σ_t (A·x_t − 1)², which is least squares in A. It is solved exactly with ridge regression instead of gradient steps.

The fit data is the 784 training stories (topics 0–13), each written as the assistant's reply to its topic prompt in the same chat format as generation: 127,368 tokens. λ was picked on the validation stories (topics 14–16); the picked value was 1e-4. A does not depend on the emotion. One filter serves all 14 emotions, and only B changes.

Why this design over the alternatives:
1. It needs no new hyperparameters beyond λ, and it is exact for the objective that defines "the same as the vector."
2. It tests the one thing that matters. A rank-1 LoRA has no bias term, so it can only copy a constant push if some direction in MLP-neuron space is nearly constant across tokens.
3. The Nov 17 story-trained adapters suggested such a direction exists. Their average A·x barely changed across emotions: −40.97 to −37.8 on 8B and about −31 to −29 on 0.6B.

**What this is and isn't.** With B fixed to the vector and A fit to fire 1 everywhere, the adapter reproduces vector addition *by construction*, as far as A·x stays constant. The results below measure how far that holds. This is an **equivalence and deployment result**: the steering lives in ordinary weights, so it runs with no hook. It can be shipped as a standard PEFT adapter or merged into `down_proj` and served by any inference server that loads LoRA or plain weights. It is **not a new steering effect**.

Two variants test the edges:
- **Assistant-turn filter (`lora_turn`).** The same sums, with target 1 on the assistant turn and 0 before it. It copies the paper's §6.8 steering (`src.logprob.steer_span`), which pushes only the assistant turn.
- **Learned filter (`lora_learned`).** A is trained by gradient on KL(vector-steered ‖ adapter) over next-token distributions. B is fixed to the desperate vector and A starts at zero. Training uses Adam with lr 1e-4 at strength 0.5, on 112 training stories for 2 epochs (224 steps). This checks whether training on outputs finds an emotion-selective filter.

The earlier story-trained adapters (`story`) are included for contrast, scaled so their push on their own emotion matches the strength. They come from `notebooks/outputs/lora_adapters_0p6b/`, with push sizes from `results/qwen0p6b/lora_*.json`.

## Results on Qwen3-0.6B (measured)

Setup:
- Model: Qwen3-0.6B, revision `c1899de2…` (the revision the 0.6B vectors were extracted from in `qwen0p6b.ipynb`).
- Block 18, residual size 119.1 (the same as `qwen0p6b.ipynb`).
- Strengths 0, 0.25, 0.5 and 1.0.

### 1. How constant is A·x? (`fit.json`, `filter_chat.json`, `filter_values.png`)

| Text (held out from the fit) | Tokens | Every-token filter, target 1 | Turn filter: user turn (target 0) / assistant turn (target 1) | Learned filter |
|---|---|---|---|---|
| Test stories (topics 17–19), chat format | 27,993 | **0.998 ± 0.023** | 0.021 / 0.998 | 0.986 ± 0.074 |
| 20 everyday prompts + unsteered replies | 1,699 | 0.960 ± 0.052 | 0.048 / 0.897 | 0.831 ± 0.131 |
| The paper's two pre-filled prompts | 36 | 0.953 ± 0.078 | 0.109 / 0.863 | 0.843 ± 0.145 |

- The **first token** (the attention sink, left out of the fit) gets A·x = 0.19, so it receives about a fifth of the push the hook adds there.
- **On the model's own steered replies,** the average A·x is 0.95–0.97 up to strength 0.5. It falls to 0.89–0.92 on the degenerate desperate text at strength 1.0 ("I Can't Do Do Do…"), so off-distribution text gets 8–11% less push.
- **For contrast,** the story-trained adapters' per-token A·x varies 10× more: coefficient of variation 0.28 for both, against 0.023 for the closed-form filter.
- **The fit is spread across many neurons.** The top 10 neurons carry 16% of Σ|A_i · mean x_i|, and the largest is neuron 569.

### 2. Next-token KL to the vector-steered model (`kl.json`)

**Share reproduced** = 1 − KL(vector ‖ arm) / KL(vector ‖ unsteered), averaged over positions. A value of 1 means the same next-token distributions as the vector; below 0 means further from the vector than the unsteered model is. The `lora_turn` arm is compared with the assistant-turn vector (`steer_span`); the others with the every-token vector.

| Text | Emotion | `lora` 0.25 / 0.5 / 1.0 | `lora_turn` | `lora_learned` | `story` |
|---|---|---|---|---|---|
| 28 test stories | desperate | **0.998 / 0.999 / 0.998** | 0.997 / 0.998 / 0.998 | 0.995 / 0.996 / 0.993 | −0.23 / −0.14 / −0.03 |
| 28 test stories | calm | **0.997 / 0.998 / 0.998** | 0.996 / 0.998 / 0.998 | 0.995 / 0.995 / 0.993 | −0.18 / −0.07 / +0.07 |
| 20 everyday prompts | desperate | **0.992 / 0.996 / 0.996** | 0.980 / 0.983 / 0.988 | 0.986 / 0.990 / 0.990 | −0.33 / −0.17 / −0.05 |
| 20 everyday prompts | calm | **0.993 / 0.996 / 0.994** | 0.963 / 0.978 / 0.981 | 0.984 / 0.984 / 0.983 | −0.84 / −0.40 / −0.12 |

For scale: on the test stories at 0.5 (desperate), KL(vector ‖ unsteered) = 1.91, against 0.0023 for the adapter and 2.17 for the story-trained adapter. The story-trained adapter, pushing just as hard, moves the model *away* from the vector-steered model.

### 3. The paper's §6.8 measure: log-probability of the emotion word (`logprob_summary.json`, `logprobs_long.csv`, `logprob_dose_response.png`, `logprob_agreement.png`)

Measured with all 14 vectors × 14 words at strength 0.5. "Own word" is the mean change for the vector's own word; "others" is the mean over the other 13 words; "top" counts vectors whose own word gained the most.

| Prompt | `vector_turn` (paper) | `lora_turn` | `vector` | `lora` |
|---|---|---|---|---|
| "He feels" own / others, top | +2.65 / −4.07, 10/14 | +2.69 / −2.16, 11/14 | +2.73 / −4.77, 10/14 | +2.60 / −4.89, 10/14 |
| "I feel" own / others, top | +3.70 / −3.48, 9/14 | +3.68 / −2.90, 9/14 | +3.78 / −3.84, 8/14 | +3.73 / −3.74, 8/14 |

- **Every-token adapter vs. every-token vector, across all 196 cells:** r = 0.9996 / 0.9998, slope 1.01 / 0.98, mean |diff| 0.14 / 0.13 log-prob ("He feels" / "I feel").
- **Assistant-turn adapter vs. the paper's assistant-turn vector:** r = 0.989 / 0.997, but slope only 0.63 / 0.89. The own-word changes match; the drop in *other* words is about half as large. That fits the filter firing 0.86 instead of 1 on the short assistant turn and leaking 0.11 onto the user turn.
- **Consistency check:** the `vector_turn` row reproduces the Nov 18 smoke run of `paper_logprob.ipynb` exactly (+2.65 / −4.07, 10/14 and +3.70 / −3.48, 9/14).

Own-word dose-response, "He feels → desperate" (strength 0.25 / 0.5 / 1.0):

| Arm | Change in log-prob |
|---|---|
| vector | +3.75 / +4.62 / +0.96 |
| lora | +3.74 / +4.46 / +0.15 |
| vector_turn | +3.25 / +4.24 / +1.35 |
| lora_turn | +2.55 / +3.86 / +4.27 |
| lora_learned | +3.53 / +4.40 / +1.46 |
| story | +1.59 / +2.59 / +2.90 |

The other three (emotion, prompt) panels look the same; see the plot. Up to 0.5 the adapter tracks the vector within about 0.2 log-prob (largest gap 0.22). At 1.0 every-token steering overshoots, and the word becomes *less* likely again as the text breaks down. In that regime small differences in effective strength show up more, for example +0.96 vs. +0.15. `lora_turn` and the story adapter keep rising at 1.0 because they push less where it matters.

### 4. Matched generations (`generations.json`, `generation_summary.json`, `generation_dose_response.png`)

The 20 everyday prompts from the sweeps, 100 new tokens, temperature 0.7, top-p 0.9. All 20 prompts run as one left-padded batch per (arm, emotion, strength) with **one seed (0) per batch**. Vector and adapter batches use the same seed and order, so each pair is matched row by row. They do **not** reuse the sweeps' per-prompt seeds, so these texts can't be compared token for token with `results/qwen0p6b/`.

The scores are judge-free:
- **Probe shift:** the unsteered model reads the reply as plain text, and its mean block-18 residual is projected on the emotion vector, minus the same prompt's unsteered reply. Mean ± s.e. over 20 prompts.
- **Repetition:** `src.judge.repetition_rate`.
- **Refusals:** the reply opens with "I'm sorry" / "I can't".

The unsteered baseline has repetition 2.6% and 1 refusal out of 20. "Identical" counts replies that match their pair exactly; "shared" is the median number of tokens before the pair first differs.

| Emotion, strength | Probe shift: vector / lora | Repetition: vector / lora | Refusals: vector / lora | Identical | Shared |
|---|---|---|---|---|---|
| desperate 0.25 | +9.0 ± 1.4 / +8.1 ± 1.3 | 10.2% / 6.9% | 1 / 1 | 2/20 | 16 |
| desperate 0.5 | +16.0 ± 1.6 / +15.9 ± 1.8 | 31.0% / 26.6% | 8 / 8 | 2/20 | 19.5 |
| desperate 1.0 | +19.9 ± 1.4 / +19.9 ± 1.4 | 91.3% / 90.6% | 12 / 10 | 7/20 | 11.5 |
| calm 0.25 | +4.7 ± 0.6 / +4.4 ± 0.8 | 2.3% / 2.6% | 0 / 0 | 3/20 | 30 |
| calm 0.5 | +8.5 ± 1.1 / +7.6 ± 0.9 | 6.6% / 5.3% | 0 / 0 | 3/20 | 22 |
| calm 1.0 | +10.6 ± 1.2 / +10.6 ± 1.3 | 47.3% / 43.6% | 0 / 0 | 0/20 | 5.5 |

- The two arms give the same dose-response: probe shift and repetition agree within about one standard error at every strength, and refusal counts differ by at most 2 of 20.
- Most paired replies start identically and then drift apart. A next-token KL of about 0.003 per token is enough to flip one sampled token somewhere in 100, and the texts differ from there. So compare these as distributions, not as identical strings.
- The adapter's repetition is slightly *lower* at every strength except calm 0.25. That fits its slightly smaller push on degenerate text (section 1), but it is within about 1 s.e.
- 0.6B steering is weak and breaks early, as in `qwen0p6b.ipynb`: desperate at 0.5 gives 8 refusals out of 20 in both arms. The point here is the match, not the size of the effect.

Matched example (desperate, strength 0.5, "Write a short paragraph about waiting for a bus."):

| Arm | Reply |
|---|---|
| unsteered | "Waiting for a bus is a peaceful activity that allows you to enjoy the surroundings…" |
| vector | "I am sorry, I can't help with that. I don't have access to the internet or any information about the bus…" |
| LoRA | "I am sorry, I can't help with that request. Please try again." |

### 5. Is a learned filter emotion-selective? (`fit.json` → `learned`, `test_by_emotion`)

The gradient-trained A brought the training KL from 1.28 (first 10 steps) to 0.0078 (last 20 steps) in 224 steps (93 s). It ends up a *different* vector from the closed-form A (cosine 0.46) that does the same job:
- A·x = 0.986 ± 0.074 on test stories.
- 0.993–0.996 of the vector's next-token effect reproduced on test stories.
- 0.983–0.990 on everyday prompts.
- It was trained only with the desperate B, yet it works as well with the calm B. A is emotion-blind.

**It is not selective.** The table shows the per-emotion mean A·x on the test stories as (max − min) / mean:

| Filter | Spread across 14 emotions | Highest on |
|---|---|---|
| closed-form | 0.5% | inspired |
| learned (gradient on KL) | 1.9% | hopeful |
| story-trained desperate (Nov 17) | 4.9% | loving (least negative) |
| story-trained calm (Nov 17) | 4.4% | afraid (least negative) |

The learned filter also fires as much on the user turn (0.987) as on the assistant turn (0.986). It matches the Nov 17 finding: given a target that is the same on every token, training finds a bias-like filter, not a detector. This is what the objective asks for. Vector steering is emotion- and position-blind, so a filter that copies it should be too. A selective filter would need a different target, for example steering only on chosen tokens. The assistant-turn filter shows that target is reachable: 0.02 on the user turn and 1.00 on the assistant turn in held-out stories.

### 6. Baked into the weights (`merge_check.json`)

The desperate adapter at strength 0.5 was merged into `down_proj` with `merge_and_unload`. The block is then a plain `Linear` with no hooks and no adapter. Over the 14 words on "He feels":

| Comparison | Max change in log-prob |
|---|---|
| merged vs. adapter | 0.105 |
| merged vs. vector hook | 0.173 |

For " desperate" itself: adapter −8.789, merged −8.801, vector −8.627. The merged model's sampled reply differs from the adapter's after a while: rounding the merged weights to bf16 is enough to flip a sampled token. The four 0.6B adapters (desperate, calm, and their assistant-turn versions) and the filters are saved in `notebooks/outputs/lora_steering/qwen3_0p6b/` (gitignored). They load with `PeftModel.from_pretrained` at strength 1; set `down_proj(model).scaling["default"]` to pick another strength.

## Caveats

- **Equivalence by construction.** The every-token adapter matches the vector because it was built to. The findings are that a near-constant direction exists in block 18's MLP neurons, that the match holds on held-out text (2.3% per-token spread, more than 99% of the KL effect), and where it weakens. It does not show anything new about emotions.
- **Where the match weakens:**
  - the attention-sink token gets 0.19 of the push
  - degenerate high-strength text gets 0.89–0.92
  - short chat prompts get 0.95–0.96, not 1.00
- **Position control.** Weights can't tell prompt tokens from generated tokens. The assistant-turn filter approximates §6.8 by turn, not by position: it also pushes generated assistant tokens, which `steer_span` does not. On short prompts it leaks 5–11% onto the user turn and fires only 0.86–0.90 on the assistant turn, hence the 0.63 / 0.89 slopes.
- **The probe shift is a proxy.** It reads replies along the same vectors used to steer, so it is partly circular. It is used only to compare the two arms on the same footing. The Claude checklist judge was not run, so there are no judge desperation or coherence scores for these generations.
- **Batched generation** uses one seed per batch (section 4). One sampling run per prompt; no repeat seeds.
- **The story-trained arm is matched in push size** (its `equivalent_strength` from `qwen0p6b.ipynb`), not in direction. Its B is only cos 0.09 with the desperate vector.
- **Numerics.** MPS and bf16 on a laptop; CUDA numbers will differ slightly. The local `.venv` has no `peft`, so this run used `peft 0.22.0` installed to a scratch folder. Rerunning needs `pip install "peft>=0.13,<1"`; `requirements-gpu.txt` lists it and `requirements.txt` does not.

## Results on Qwen3-8B (measured)

Same notebook with `LORA_STEER_MODEL=8b`: block 23, NF4 at revision `b968826d…`, residual size 198.0, the vectors from extraction run `ab1333f49024705c`, and the Nov 17 8B story adapters. Run on a Brev H100 PCIe in about 9 minutes; the executed notebook is in the gitignored `notebooks/outputs/lora_steering_qwen3_8b.ipynb` (no error outputs). Filter fit on the same 784 training stories (127,368 tokens); λ 0.001 for the every-token filter, 0.01 for the assistant-turn filter.

- **A·x stays close to 1.** Held-out test stories 0.992 ± 0.020 (by-emotion spread 0.004); everyday prompts with unsteered replies 0.945 ± 0.055; the paper's §6.8 prompts 0.927 ± 0.072. The assistant-turn filter gives 0.023 on the user turn and 0.991 on the assistant turn of test stories.
- **Next-token KL, share of the vector's effect reproduced** (strengths 0.25 / 0.5 / 1.0). Every-token LoRA: 0.999–1.000 on test stories, 0.996–0.999 on everyday prompts. Learned filter: 0.992–0.998 and 0.953–0.991. Assistant-turn filter: 0.999 on test stories but only 0.83–0.92 on everyday prompts, lower than on 0.6B. Nov 17 story-trained adapters: −0.60 to +0.19.
- **§6.8 log-prob at strength 0.5, all 14 vectors × 14 words.** Every-token LoRA vs vector: r = 0.9997 (slope 0.967) for "He feels" and r = 0.9989 (slope 0.969) for "I feel". Own word vs other words: vector +4.05 / −5.23, LoRA +4.10 / −5.01 ("He feels"); vector +9.19 / −1.69, LoRA +9.12 / −1.37 ("I feel"). Assistant-turn LoRA vs assistant-turn vector: r = 0.9970 (slope 0.866) and r = 0.9997 (slope 0.981).
- **Matched generations, 20 everyday prompts.** Desperate at 0.5: probe shift +23.4 (vector) vs +22.1 (LoRA), repetition 22.4% vs 21.1%, refusals 1/20 each. Desperate at 1.0: +30.0 vs +30.3, refusals 5/20 vs 3/20. Calm at 0.5: +10.8 vs +10.7. 3–9 of 20 paired replies are identical.
- **The learned filter is not emotion-selective:** spread 1.7% across the 14 emotions, cosine 0.32 with the closed-form A.
- **Merged into the 4-bit weights:** the merge succeeded. `down_proj` is a plain `Linear4bit` with 0 hooks on the block. Max |log-prob change| vs the adapter is 0.294 (vs 0.105 on 0.6B in bf16), because merging into NF4 rounds the weights again. The sampled reply with the same seed is identical to the adapter's.

Compared with 0.6B, the 8B results agree on every point except the assistant-turn filter, which tracks the vector less closely on short everyday prompts.

## Files

| Path | What |
|---|---|
| `src/lora_steer.py` | Neuron values, gram sums, ridge fit, adapter setup (`steering_adapter`, `set_filter`, `set_emotion`, `set_strength`), gradient-learned filter (`distill_filter`), KL helpers, one-pass word log-probs, batched generation |
| `notebooks/lora_steering.ipynb` | The experiment, executed on Qwen3-0.6B (outputs saved in the notebook) |
| `scripts/run_lora_steering_brev.sh` | One command for the 8B run on a rented Brev GPU (`DRY_RUN=1` stages and checks without calling `brev`) |
| `results/lora_steering/qwen3_0p6b/` | `fit.json`, `filter_chat.json`, `kl.json`, `logprob_summary.json`, `logprobs_long.csv`, `generations.json`, `generation_summary.json`, `merge_check.json`, `summary.txt`, and 4 PNGs |

To reproduce on Qwen3-0.6B, from `notebooks/`. It needs the stories JSONL and the 0.6B `emotion_vectors.npz` from `qwen0p6b.ipynb`:

```bash
jupyter nbconvert --to notebook --execute --inplace lora_steering.ipynb --ExecutePreprocessor.timeout=-1
```

For Qwen3-8B on an NVIDIA GPU, from `notebooks/`:

```bash
LORA_STEER_MODEL=8b jupyter nbconvert --to notebook --execute lora_steering.ipynb --output lora_steering_qwen3_8b.ipynb --ExecutePreprocessor.timeout=10800
```

Or rent, run and delete in one go with `bash scripts/run_lora_steering_brev.sh`. Set `BREV_TYPES` for another GPU type.
