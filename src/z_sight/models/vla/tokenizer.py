"""FAST action-token adapter for the Qwen tokenizer.

The chat prefix is built by ``ZSightFinalize`` (native Qwen chat format, discrete state in
the user turn under ``model_type="fast"``); this class only owns the action postfix:

  - FAST codes map onto APPENDED dedicated ``<robot_action_i>`` tokens (contiguous
    ID-pinned block registered by :func:`ensure_action_tokens`, embedding/lm_head
    grow-only resize with mean-init). Qwen's packed BPE tail is never reused.
  - The postfix is ``[mapped FAST ids ..., <|im_end|>]`` — the assistant-turn
    terminator doubles as the decode stop token.
"""

from __future__ import annotations

import logging

import numpy as np

import torch

from z_sight.tokenizer.fast import FastActionTokenizer

logger = logging.getLogger(__name__)

# Appended action-token vocabulary.
# One source of truth; never change the format string once checkpoints exist.
ACTION_TOKEN_FMT = "<robot_action_{i}>"


def get_action_tokens(n: int) -> list[str]:
    return [ACTION_TOKEN_FMT.format(i=i) for i in range(n)]


def _init_new_rows(weight: torch.Tensor, start: int) -> None:
    """Mean-of-existing-rows init (guideline §5; never random-init)."""
    if start >= weight.shape[0]:
        return
    with torch.no_grad():
        ref = weight[:start].mean(dim=0, keepdim=True)
        weight[start:].copy_(ref.expand_as(weight[start:]))


def ensure_action_tokens(tokenizer, model=None, num_tokens: int = 2048) -> tuple[int, int]:
    """Idempotent, ID-validated registration + grow-only resize (guideline §3-§5).

    Returns the pinned contiguous (min_id, max_id) of the action block. ``model``
    (a ForConditionalGeneration) is resized with mean-init on BOTH the input
    embedding and lm_head; pass None for tokenizer-only callers (the processor).
    """
    toks = get_action_tokens(num_tokens)
    vocab = tokenizer.get_vocab()
    has_first = toks[0] in vocab
    has_all = has_first and all(t in vocab for t in toks)
    if has_first and not has_all:
        raise ValueError(
            "partial action-token set in tokenizer — corrupted/mismatched tokenizer state"
        )
    if not has_first:
        tokenizer.add_special_tokens({"additional_special_tokens": toks})
    ids = tokenizer.convert_tokens_to_ids(toks)
    lo, hi = int(ids[0]), int(ids[-1])
    if list(ids) != list(range(lo, lo + num_tokens)):
        raise ValueError("action-token IDs are not a contiguous block — refusing to remap")
    if model is not None:
        emb = model.get_input_embeddings()
        old = emb.weight.shape[0]
        target = max(len(tokenizer), hi + 1, old)
        if old < target:
            # mean_resizing=False: HF would otherwise fit a multivariate normal over
            # the whole (vocab, hidden) table just to init rows we overwrite below.
            model.resize_token_embeddings(target, mean_resizing=False)
            # Init from min(old, lo): rows in [lo, old) are pre-existing PADDING rows
            # (vocab_size > tokenizer len on stock Qwen) that the block now occupies.
            _init_new_rows(model.get_input_embeddings().weight, min(old, lo))
            head = model.get_output_embeddings()
            if head is not None:
                _init_new_rows(head.weight, min(old, lo))
                if getattr(head, "bias", None) is not None:
                    with torch.no_grad():
                        head.bias[min(old, lo):].zero_()
            model.config.vocab_size = target
            if hasattr(model.config, "text_config"):
                model.config.text_config.vocab_size = target
        assert model.get_input_embeddings().weight.shape[0] >= hi + 1
        assert model.get_output_embeddings().weight.shape[0] >= hi + 1
    return lo, hi


class QwenFastPromptTokenizer:
    def __init__(self, tokenizer, fast_pretrained: str | None = None,
                 max_action_tokens: int = 256, clip_bound: float = 1.0):
        self._tokenizer = tokenizer
        self._fast = FastActionTokenizer(pretrained=fast_pretrained)
        self._fast_pretrained = fast_pretrained
        self._max_action_tokens = max_action_tokens
        self._clip_bound = float(clip_bound)
        eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if eos is None:
            raise ValueError("tokenizer lacks <|im_end|> — not a Qwen tokenizer?")
        self.eos_id = int(eos)
        # Appended dedicated tokens (guideline decision: never reuse the packed Qwen
        # BPE tail). Tokenizer-side registration only; the model is resized by
        # build_qwen_model via the same idempotent ensure_action_tokens.
        self.action_token_min, self.action_token_max = ensure_action_tokens(
            tokenizer, model=None, num_tokens=self._fast.vocab_size
        )
        # Truncation is warn-and-cut by design, but the warning fires inside DataLoader
        # workers that have no handler; count so callers can read the totals.
        self._n_tokenize_calls = 0
        self._n_truncated = 0

    @property
    def fast(self) -> FastActionTokenizer:
        return self._fast

    @property
    def fast_vocab_size(self) -> int:
        return int(self._fast.vocab_size)

    @property
    def truncation_stats(self) -> dict[str, int | float]:
        calls = self._n_tokenize_calls
        return {
            "calls": calls,
            "truncated": self._n_truncated,
            "fraction": (self._n_truncated / calls) if calls else 0.0,
        }

    def act_to_qwen(self, tokens) -> np.ndarray:
        """FAST ids -> Qwen ids (pinned contiguous block)."""
        return self.action_token_min + np.asarray(tokens)

    def qwen_to_act(self, ids) -> np.ndarray:
        """Qwen ids -> FAST ids (out-of-block ids go negative / >= vocab, filterable)."""
        return np.asarray(ids) - self.action_token_min

    def action_postfix(self, actions: np.ndarray) -> list[int]:
        """(H, D) normalized actions -> ``[mapped FAST ids ..., <|im_end|>]``."""
        self._n_tokenize_calls += 1
        # FAST's DCT+BPE coding assumes quantile-normalized actions in [-1, 1]; a
        # degenerate stats dim can scale a sample far outside and overflow the
        # tokenizer's chr() codepoint space.
        b = self._clip_bound
        act = self._fast.encode(np.clip(np.asarray(actions), -b, b)[None])[0]
        ids = self.act_to_qwen(act).tolist() + [self.eos_id]
        if len(ids) > self._max_action_tokens:
            self._n_truncated += 1
            logger.warning(
                "FAST action postfix is %d tokens, truncating to max_action_tokens=%d — "
                "the action tail is cut off; consider raising model.max_action_tokens.",
                len(ids), self._max_action_tokens,
            )
            ids = ids[: self._max_action_tokens]
        return ids

    def extract_actions(self, tokens, action_horizon: int, action_dim: int) -> np.ndarray:
        """Generated Qwen ids (one sample) -> (H, D) normalized actions.

        Cuts at the first ``<|im_end|>``, inverse-maps, and drops anything outside the
        FAST range (undecodable garbage degrades to zeros inside ``decode``).
        """
        arr = np.asarray(tokens).reshape(-1)
        stop = np.nonzero(arr == self.eos_id)[0]
        if stop.size:
            arr = arr[: stop[0]]
        act = self.qwen_to_act(arr)
        act = act[(act >= 0) & (act < self._fast.vocab_size)]
        return self._fast.decode(
            [act.tolist()], time_horizon=action_horizon, action_dim=action_dim
        )[0].astype(np.float32)
