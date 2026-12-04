"""Steering baked into a rank-1 LoRA: the adapter does what src.steering.steer does, without a hook.

Vector steering adds strength × norm × v to every token's residual stream after block `layer`.
A rank-1 LoRA on that block's down_proj adds B·(A·x) at the same place, where x is the block's MLP
neuron values for the token. We fix B = norm × v and choose A so that A·x ≈ 1 on every token. Then the
adapter adds ≈ norm × v per token, and its scale plays the role of the strength.

This is distillation from the steered model's hidden states. The adapter writes where the vector is
added, so matching the block output on every token matches the whole steered model. With B fixed, the
loss Σ_t ‖B·(A·x_t) − norm·v‖² = norm² · Σ_t (A·x_t − 1)² is least squares in A, so we solve it
exactly (ridge regression) instead of taking gradient steps. A does not depend on the emotion:
one filter, and one write direction per emotion.

A second target, A·x ≈ 1 on the assistant turn and 0 before it, copies the paper's §6.8 steering
(src.logprob.steer_span), which pushes only the assistant turn. It uses the same sums.

distill_filter learns A by gradient instead: KL from the vector-steered model's next-token distribution,
with B fixed. It checks whether training on outputs finds the same, emotion-blind filter.
"""
import torch

from .lora import add_adapter, down_proj
from .logprob import word_ids, word_logprobs
from .steering import LAYER, steer


def neuron_values(model, ids, layer=LAYER):
    """MLP neuron values (the input of down_proj) at `layer` for every token of ids [1, T]: [T, d_mlp] float32, CPU."""
    seen = {}

    def pre(module, args):
        seen["x"] = args[0][0].float().cpu()

    handle = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(pre)
    try:
        with torch.inference_mode():
            model.model(input_ids=ids.to(model.device), use_cache=False)  #the blocks only
    finally:
        handle.remove()
    return seen["x"]


def gram(model, seqs, layer=LAYER):
    """Sums for the least-squares fits, over every token but the first, in float64.

    seqs: (ids [1, T], start) pairs, start = where the assistant turn begins (src.logprob.prefilled_prompt).
    Returns (G, s_all, n_all, s_turn, n_turn): G = Σ x xᵀ over all tokens; s_all and n_all = Σ x and the
    token count over all tokens; s_turn and n_turn = the same from `start` on.
    The first token is left out, as in residual_norms: it is an attention sink, unlike every other token.
    """
    #float64 on an NVIDIA GPU if there is one (MPS has no float64), else on the CPU
    dev = model.device if model.device.type == "cuda" else torch.device("cpu")
    d = model.config.intermediate_size
    G = torch.zeros(d, d, dtype=torch.float64, device=dev)
    s_all = torch.zeros(d, dtype=torch.float64, device=dev)
    s_turn = torch.zeros(d, dtype=torch.float64, device=dev)
    n_all = n_turn = 0
    for ids, start in seqs:
        x = neuron_values(model, ids, layer).to(dev, torch.float64)
        G += x[1:].T @ x[1:]
        s_all += x[1:].sum(0)
        s_turn += x[max(start, 1):].sum(0)
        n_all += x.shape[0] - 1
        n_turn += x.shape[0] - max(start, 1)
    return G.cpu(), s_all.cpu(), n_all, s_turn.cpu(), n_turn


def solve_filter(G, s, n, lam):
    """A minimizing Σ_t (A·x_t − y_t)² + ridge, where s = Σ_t y_t x_t and n = Σ_t y_t (y = 1 or 0 per token).

    lam is relative to the average diagonal of G, so one value works for models of any size. Ridge
    shrinks A a little, so A is rescaled until the average A·x over the target tokens (y = 1) is exactly 1.
    """
    #float64 on an NVIDIA GPU if there is one, else on the CPU
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G, s = G.to(dev), s.to(dev)
    ridge = lam * G.diagonal().mean() * torch.eye(G.shape[0], dtype=G.dtype, device=dev)
    A = torch.linalg.solve(G + ridge, s)
    return (A * n / (A @ s)).float().cpu()


def filter_values(model, ids, A, layer=LAYER):
    """A·x for every token of ids [1, T] (first token included): [T]."""
    return neuron_values(model, ids, layer) @ A.float().cpu()


def steering_adapter(model, A, vector, norm, layer=LAYER):
    """Attach a frozen rank-1 LoRA (src.lora.add_adapter) with A = the fitted filter and B = norm × vector.

    Its push on a token is strength × norm × vector × (A·x). It starts at strength 0 (exactly off).
    """
    peft_model = add_adapter(model, layer=layer)
    set_filter(peft_model, A, layer)
    set_emotion(peft_model, vector, norm, layer)
    for p in peft_model.parameters():
        p.requires_grad_(False)  #nothing is left to train
    set_strength(peft_model, 0.0, layer)
    return peft_model


def distill_filter(model, peft_model, seqs, vector, norm, strength=0.5, layer=LAYER, epochs=1, lr=1e-4, seed=0, log=print):
    """Learn A by gradient: minimize KL(vector-steered || adapter) on the next-token distributions of `seqs`.

    model is the base model that peft wrapped in place (the hook goes on it). B stays fixed at norm × vector,
    A starts at zero, and the adapter runs at `strength`. Returns the loss at every step; A is left in the adapter.
    """
    mod = down_proj(peft_model, layer)
    A = mod.lora_A["default"].weight
    set_emotion(peft_model, vector, norm, layer)
    with torch.no_grad():
        A.zero_()
    A.requires_grad_(True)
    opt = torch.optim.Adam([A], lr=lr)
    torch.manual_seed(seed)
    losses = []
    for epoch in range(epochs):
        for i in torch.randperm(len(seqs)).tolist():
            ids = seqs[i][0].to(model.device)
            #teacher: the vector added by a hook, adapter off
            set_strength(peft_model, 0.0, layer)
            with torch.no_grad(), steer(model, vector, strength, norm, layer=layer):
                ref = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
            #student: the adapter at the same strength, no hook
            set_strength(peft_model, strength, layer)
            logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
            loss = kl(ref, logp).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        log(f"epoch {epoch + 1}: mean KL {sum(losses[-len(seqs):]) / len(seqs):.4f}")
    A.requires_grad_(False)
    set_strength(peft_model, 0.0, layer)
    return losses


def set_filter(model, A, layer=LAYER):
    """Swap the adapter's filter A (shape [d_mlp]), e.g. every token vs. the assistant turn only."""
    with torch.no_grad():
        down_proj(model, layer).lora_A["default"].weight.copy_(A[None])


def set_emotion(model, vector, norm, layer=LAYER):
    """Point the adapter's write direction B at `vector` (unit length), times the residual size `norm`."""
    with torch.no_grad():
        down_proj(model, layer).lora_B["default"].weight.copy_((norm * vector)[:, None])


def set_strength(model, strength, layer=LAYER, adapter="default"):
    """Scale the adapter's push: 0 turns it off exactly; 0.5 pushes like steer(..., strength=0.5)."""
    down_proj(model, layer).scaling[adapter] = strength


def next_token_logprobs(model, ids):
    """log-softmax of the next-token logits at every position of ids [1, T]: [T, vocab] float32."""
    with torch.inference_mode():
        return torch.log_softmax(model(ids.to(model.device)).logits[0].float(), dim=-1)


def kl(ref, other):
    """Per-position KL(ref || other) between two [T, vocab] log-prob tables from next_token_logprobs."""
    return (ref.exp() * (ref - other)).sum(-1)


def next_word_logprobs(model, tok, ids, words):
    """Same as src.logprob.word_logprobs, but one forward pass for all words when each is a single token.

    The next-word distribution after `ids` doesn't depend on which word follows, so one pass is enough.
    Falls back to word_logprobs if any word is split into several tokens.
    """
    tokens = [word_ids(tok, w) for w in words]
    if any(len(t) != 1 for t in tokens):
        return word_logprobs(model, tok, ids, words)
    logp = next_token_logprobs(model, ids)[-1]
    return [logp[t[0]].item() for t in tokens]


def generate_batch(model, tok, prompts, seed=0, max_new_tokens=100, temperature=0.7, top_p=0.9):
    """src.steering.generate for many prompts in one call (left padding, same sampling settings).

    One seed covers the whole batch, so rows don't get their own seeds. Two runs with the same prompts,
    order and seed are still matched row by row, which is what a vector vs. adapter comparison needs.
    """
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False) for p in prompts]
    side, tok.padding_side = tok.padding_side, "left"
    try:
        inp = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    finally:
        tok.padding_side = side
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    return [tok.decode(o[inp.input_ids.shape[1]:], skip_special_tokens=True) for o in out]
