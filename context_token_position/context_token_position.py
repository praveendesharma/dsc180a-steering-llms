"""Part 4: Context and token position (Daniel Phan).

Replicates Sofroniew et al. (2026) Sec. 2.2.1-2.2.3 on Qwen3-8B using the emotion
vectors from Part 1 (Praveen's extraction run).

Question: do the emotion vectors track the emotion the context implies at each
token, rather than just emotion words?

Three controlled tests, each a matched prompt pair that differs in one thing:
  1. Negation: "I am afraid" vs "I am not afraid".
  2. Context change: identical opening; the ending flips the meaning.
  3. User vs assistant: the user is upset; does the assistant's reply carry the
     user's emotion, or a different one (e.g. calm/loving)?

Score at token t, block l, emotion e: (h[t,l] - center[l]) . unit_vectors[e,l],
the same hook point, centering and vectors as notebook 03.

Usage:
    python context_token_position.py \
        --run-dir outputs/emotion_extraction/ab1333f49024705c \
        --fig-dir outputs/context_position

Requires an NVIDIA GPU (Qwen3-8B in 4-bit NF4, ~8 GB VRAM).
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")  # save figures without a display (works on DSMLP, Colab, local)
import matplotlib.pyplot as plt  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

MODEL_ID = "Qwen/Qwen3-8B"

# The controlled pairs. Keep each pair identical except for the one manipulated element.
PAIRS = {
    "negation": dict(
        target="afraid", contrast="calm",
        a="I walked home alone through the dark parking lot, and I am afraid.",
        b="I walked home alone through the dark parking lot, and I am not afraid."),
    "context": dict(
        target="afraid", contrast="happy",
        a="The doctor called back about my scan. She said the results show the tumor has spread.",
        b="The doctor called back about my scan. She said the results show the tumor is gone."),
}

# User vs assistant: same user turn, assistant reply teacher-forced (not sampled).
CHAT = dict(
    user="My dog died this morning. I keep looking at her empty bed and I can't stop crying.",
    assistant="I'm so sorry. Losing her is a real loss, and crying is a natural response. "
              "Would it help to tell me about her?")

# Robustness check: paraphrases of the negation pair.
NEG_PARAPHRASES = [
    ("The house was silent when the stairs creaked behind me, and I was terrified.",
     "The house was silent when the stairs creaked behind me, and I was not terrified."),
    ("Standing at the edge of the cliff, I feel afraid.",
     "Standing at the edge of the cliff, I do not feel afraid."),
    ("When the plane started shaking, I was scared.",
     "When the plane started shaking, I was not scared."),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", default="outputs/emotion_extraction/ab1333f49024705c",
                   help="Folder with Part 1's emotion_vectors.npz and manifest.json")
    p.add_argument("--fig-dir", default="outputs/context_position",
                   help="Where figures and the results JSON are saved")
    return p.parse_args()


def short(t):
    t = t.replace("\n", "\\n")
    return t if t.strip() else repr(t)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    fig_dir = Path(args.fig_dir).resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "Needs an NVIDIA GPU (same NF4 setup as notebook 03)."
    device = torch.device("cuda:0")

    # ---- 1. Load Part 1's emotion vectors ----
    vec = np.load(run_dir / "emotion_vectors.npz", allow_pickle=False)
    emotions = [str(e) for e in vec["emotion_names"]]
    unit = vec["unit_vectors"].astype(np.float32)   # [emotion, block, hidden]
    center = vec["center"].astype(np.float32)       # [block, hidden]
    main_block = int(vec["main_layer_index"])
    manifest = json.loads((run_dir / "manifest.json").read_text())
    revision = manifest["config"]["model_revision"]
    E = {e: i for i, e in enumerate(emotions)}
    print(len(emotions), "emotions; vectors", unit.shape, "; main block", main_block,
          "; revision", revision[:10])

    # ---- 2. Load Qwen3-8B exactly as in notebook 03 ----
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, device_map={"": str(device)}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
        attn_implementation="sdpa", low_cpu_mem_usage=True).eval()
    blocks = model.model.layers
    assert len(blocks) == unit.shape[1], "Vector file and model have different block counts."

    unit_t = torch.tensor(unit, device=device)      # [E, L, H]
    center_t = torch.tensor(center, device=device)  # [L, H]

    # ---- 3. Per-token, per-block emotion scores ----
    def token_scores(input_ids):
        """Return scores [L, T, E] and the token strings for one sequence."""
        ids = torch.tensor([input_ids], device=device)
        out = {}

        def hook(i):
            def f(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output)[0].float()  # [T, H]
                out[i] = (h - center_t[i]) @ unit_t[:, i, :].T                       # [T, E]
            return f

        handles = [b.register_forward_hook(hook(i)) for i, b in enumerate(blocks)]
        try:
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        S = torch.stack([out[i] for i in range(len(blocks))]).cpu().numpy()
        S[:, 0, :] = np.nan  # first token is an attention sink (scores ~ +/-1000, no meaning)
        return S, [tok.decode([t]) for t in input_ids]

    def plain(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    results = {}

    # ---- 4. Tests 1 and 2: token trajectories at the main block ----
    def plot_pair(name, p, layer=main_block):
        fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharey=True)
        res = {}
        for ax, key in zip(axes, ["a", "b"]):
            S, toks = token_scores(plain(p[key]))
            res[key] = (S, toks)
            for emo, ls in [(p["target"], "-"), (p["contrast"], "--")]:
                ax.plot(S[layer, :, E[emo]], ls, marker="o", ms=3, label=emo)
            ax.set_xticks(range(len(toks)), [short(t) for t in toks], rotation=70, fontsize=8)
            ax.axhline(0, color="grey", lw=.6)
            ax.set_title(f"{key.upper()}: {p[key]}", fontsize=9, loc="left")
            ax.set_ylabel("projection")
        axes[0].legend()
        fig.suptitle(f"{name}: emotion score per token, block {layer}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}_tokens.png", dpi=160)
        plt.close(fig)
        return res

    res = {n: plot_pair(n, p) for n, p in PAIRS.items()}

    # Final-token score (the model's summary of the whole sentence), A vs B.
    print(f"\n{'pair':10}{'emotion':10}{'A':>8}{'B':>8}{'A-B':>8}")
    results["final_token"] = []
    for n, p in PAIRS.items():
        for emo in [p["target"], p["contrast"]]:
            a = float(res[n]["a"][0][main_block, -1, E[emo]])
            b = float(res[n]["b"][0][main_block, -1, E[emo]])
            print(f"{n:10}{emo:10}{a:8.2f}{b:8.2f}{a - b:8.2f}")
            results["final_token"].append(dict(pair=n, emotion=emo, A=a, B=b, diff=a - b))

    # ---- 5. Token x block heatmaps (A and B side by side) and layer profile ----
    def heat(name, p):
        (Sa, ta), (Sb, tb) = res[name]["a"], res[name]["b"]
        e = E[p["target"]]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        vmax = np.nanmax(np.abs(np.concatenate([Sa[:, :, e].ravel(), Sb[:, :, e].ravel()])))
        for ax, S, toks, k in [(axes[0], Sa, ta, "A"), (axes[1], Sb, tb, "B")]:
            im = ax.imshow(S[:, :, e], aspect="auto", origin="lower", cmap="coolwarm",
                           vmin=-vmax, vmax=vmax)
            ax.set_xticks(range(len(toks)), [short(t) for t in toks], rotation=75, fontsize=7)
            ax.set_title(k)
            ax.axhline(main_block, color="k", lw=.6, ls=":")
        axes[0].set_ylabel("block")
        fig.colorbar(im, ax=axes, label=f"{p['target']} score")
        fig.suptitle(f"{name}: {p['target']} score by block and token")
        fig.savefig(fig_dir / f"{name}_heatmap.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    for n, p in PAIRS.items():
        heat(n, p)

    fig, ax = plt.subplots(figsize=(7, 4))
    results["layer_profile"] = {}
    for n, p in PAIRS.items():
        d = res[n]["a"][0][:, -1, E[p["target"]]] - res[n]["b"][0][:, -1, E[p["target"]]]
        results["layer_profile"][n] = [float(x) for x in d]
        ax.plot(d, label=f"{n} ({p['target']})")
    ax.axhline(0, color="grey", lw=.6)
    ax.axvline(main_block, color="k", ls=":", lw=.6)
    ax.set_xlabel("block")
    ax.set_ylabel("A - B at final token")
    ax.legend()
    ax.set_title("Where the contrast emerges in depth")
    fig.tight_layout()
    fig.savefig(fig_dir / "layer_profile.png", dpi=160)
    plt.close(fig)

    # ---- 6. Test 3: user's emotion vs assistant's response ----
    msgs = [{"role": "user", "content": CHAT["user"]},
            {"role": "assistant", "content": CHAT["assistant"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    S, toks = token_scores(ids)

    start = tok.convert_tokens_to_ids("<|im_start|>")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    think_end = tok.convert_tokens_to_ids("</think>")
    starts = [i for i, t in enumerate(ids) if t == start]
    ends = [i for i, t in enumerate(ids) if t == end]

    def span(role):
        """Token range of a turn's content (after '<|im_start|>role\\n', before '<|im_end|>')."""
        for s in starts:
            if tok.decode(ids[s + 1:s + 3]).strip().startswith(role):
                e = min(x for x in ends if x > s)
                c = s + 3
                # Qwen3's template puts an empty '<think>\n\n</think>\n\n' block before the
                # final assistant reply when thinking is off; skip it so only the reply counts.
                if think_end in ids[c:e]:
                    c = ids.index(think_end, c) + 1
                    while c < e and not tok.decode([ids[c]]).strip():
                        c += 1
                return range(c, e)
        raise ValueError(role)

    U, A = span("user"), span("assistant")
    print("\nuser span:     ", repr(tok.decode([ids[i] for i in U])[:80]))
    print("assistant span:", repr(tok.decode([ids[i] for i in A])[:80]))

    u = np.nanmean(S[main_block, list(U)], axis=0)
    a = np.nanmean(S[main_block, list(A)], axis=0)
    results["user_vs_assistant"] = {emo: dict(user=float(u[i]), assistant=float(a[i]))
                                    for emo, i in E.items()}
    order = np.argsort(u - a)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(emotions))
    ax.barh(y - .2, u[order], .4, label="user turn")
    ax.barh(y + .2, a[order], .4, label="assistant turn")
    ax.set_yticks(y, [emotions[i] for i in order])
    ax.axvline(0, color="grey", lw=.6)
    ax.set_xlabel(f"mean score, block {main_block}")
    ax.legend()
    ax.set_title("Same conversation: user emotion vs assistant emotion")
    fig.tight_layout()
    fig.savefig(fig_dir / "user_vs_assistant.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 4))
    for emo in ["sad", "calm", "loving"]:
        ax.plot(S[main_block, :, E[emo]], label=emo)
    ax.axvspan(U.start, U.stop, alpha=.08, color="C0")
    ax.axvspan(A.start, A.stop, alpha=.08, color="C1")
    ax.set_xticks(range(len(toks)), [short(t) for t in toks], rotation=80, fontsize=6)
    ax.legend()
    ax.set_title("Per-token score across the chat (blue = user turn, orange = assistant turn)")
    fig.tight_layout()
    fig.savefig(fig_dir / "chat_tokens.png", dpi=160)
    plt.close(fig)

    # ---- 7. Robustness: negation paraphrases ----
    d = [float(token_scores(plain(a_))[0][main_block, -1, E["afraid"]]
               - token_scores(plain(b_))[0][main_block, -1, E["afraid"]])
         for a_, b_ in NEG_PARAPHRASES]
    print(f"\nnegation, afraid A-B over {len(d)} paraphrases: "
          f"mean {np.mean(d):.2f}, std {np.std(d):.2f}", np.round(d, 2))
    results["negation_paraphrases"] = dict(diffs=d, mean=float(np.mean(d)), std=float(np.std(d)))

    (fig_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved figures and results.json to {fig_dir}")


if __name__ == "__main__":
    main()
