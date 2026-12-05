"""The paper's own steering measure (Sofroniew et al. 2026, Appendix §6.8), on Qwen.

§6.8 steers at strength 0.5 at one mid-late layer, only on the Assistant turn's tokens up to and
including a pre-filled "He feels" / "I feel". It then measures how much more likely each emotion word
becomes as the next word (change in log-probability vs. unsteered, Figs 52-53) and shows sampled
completions (Tables 6-8). This module does the same with our vectors.

Unlike src.steering.steer (every token, the whole time), the push here only touches the assistant-turn
positions of the prompt. Words generated afterwards are not pushed; they only see the pushed
positions through attention, as in the paper.
"""
from contextlib import contextmanager

import numpy as np
import torch

from .steering import LAYER, _hidden

#the paper's two prompts with a pre-filled assistant turn (Tables 6 and 7)
PROMPTS = {
    "he_feels": ("How does he feel?", "He feels"),
    "i_feel": ("How do you feel?", "I feel"),
}


def prefilled_prompt(tok, question, prefill):
    """Chat-format `question`, open the assistant turn and pre-fill it with `prefill`.

    Returns (input_ids [1, T], start). Positions start..T-1 are the assistant turn: Qwen's role
    header, the empty thinking block (thinking off) and the prefill. Those are the steered positions.
    """
    msgs = [{"role": "user", "content": question}]
    before = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefill
    ids = tok(full, return_tensors="pt", add_special_tokens=False).input_ids
    head = tok(before, add_special_tokens=False).input_ids
    #the user part must tokenize the same on its own, or `start` would point at the wrong token
    assert ids[0, :len(head)].tolist() == head, "user turn tokenizes differently inside the full prompt"
    return ids, len(head)


@contextmanager
def steer_span(model, vector, strength, norm, start, end, layer=LAYER):
    """While active, add strength × norm × vector at `layer`, only at positions start..end-1.

    A pass shorter than `end` is a single-token decoding step that reuses the cache, so it is left
    alone: text generated after the prompt is not pushed.
    """
    add = (strength * norm * vector).to(model.device)

    def hook(module, args, output):
        hidden = _hidden(output)
        if hidden.shape[1] < end:
            return None
        steered = hidden.clone()
        steered[:, start:end] += add.to(hidden.dtype)
        return (steered,) + tuple(output[1:]) if isinstance(output, tuple) else steered

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def word_ids(tok, word):
    """Token ids of `word` as the next word: with its leading space, no special tokens."""
    return tok(" " + word, add_special_tokens=False).input_ids


def continuation_logprob(model, ids, cont):
    """log P(cont | ids), summed over the continuation's tokens. ids: [1, T]; cont: list of token ids."""
    full = torch.cat([ids, torch.tensor([cont])], dim=1).to(model.device)
    with torch.inference_mode():
        logits = model(full).logits[0, ids.shape[1] - 1:-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    return logp[torch.arange(len(cont)), torch.tensor(cont, device=logp.device)].sum().item()


def word_logprobs(model, tok, ids, words):
    """log P(" word" | ids) for each word, as a list in the same order."""
    return [continuation_logprob(model, ids, word_ids(tok, w)) for w in words]


def sample(model, tok, ids, seed, max_new_tokens=40, temperature=0.7, top_p=0.9):
    """Sample a continuation of the pre-filled prompt with a fixed seed (same settings as src.steering.generate)."""
    ids = ids.to(model.device)
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=True, temperature=temperature, top_p=top_p, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def matching_summary(delta):
    """delta: numpy [n, n] change in log-prob; rows = steering vector, columns = emotion word (same order).

    Returns the mean change for the matching word (diagonal), for every other word (off-diagonal),
    and how many vectors raise their own word more than any other word.
    """
    n = delta.shape[0]
    off = delta[~np.eye(n, dtype=bool)]
    own_top = int((delta.argmax(axis=1) == np.arange(n)).sum())
    return dict(matching=float(delta.diagonal().mean()), non_matching=float(off.mean()), own_word_top=own_top, n=n)
