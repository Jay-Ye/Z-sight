"""FAST action tokenizer (Physical Intelligence)

Sources, resolved by :func:`resolve_pretrained`:
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_FAST_REPO = "physical-intelligence/fast"
OFFICIAL_FAST_REVISION = "ec4d7aa71691cac0b8bed6942be45684db2110f4"
FITTED_TOKENIZER_DIR = _REPO_ROOT / "assets" / "tokenizers"


def resolve_pretrained(pretrained: str | Path | None) -> Path:
    """None/'official' -> the pinned Hub snapshot; else a path or an assets/tokenizers name."""
    if pretrained in (None, "official"):
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(OFFICIAL_FAST_REPO, revision=OFFICIAL_FAST_REVISION))
    p = Path(pretrained)
    if (p / "tokenizer.json").exists():
        return p
    cand = FITTED_TOKENIZER_DIR / str(pretrained)
    if (cand / "tokenizer.json").exists():
        return cand
    raise FileNotFoundError(
        f"No FAST tokenizer at {p} or {cand}; "
        f"available fitted: {[q.name for q in FITTED_TOKENIZER_DIR.glob('*/') if (q / 'tokenizer.json').exists()]}"
    )


def _patched_decode(self, tokens, *, time_horizon=None, action_dim=None):
    """Upstream ``decode`` + the length fix: pad/truncate the decoded DCT coefficients
    to ``time_horizon * action_dim`` before the reshape (malformed model output would
    otherwise crash the reshape instead of degrading gracefully).
    see https://huggingface.co/physical-intelligence/fast/discussions/4
    """
    from scipy.fft import idct

    self.time_horizon = time_horizon or self.time_horizon or self.called_time_horizon
    self.action_dim = action_dim or self.action_dim or self.called_action_dim
    self.called_time_horizon = self.time_horizon
    self.called_action_dim = self.action_dim
    assert (
        self.time_horizon is not None and self.action_dim is not None
    ), "Tokenizer not initialized, call encode() once or pass in time_horizon and action_dim."

    decoded_actions = []
    for token in tokens:
        try:
            decoded_tokens = self.bpe_tokenizer.decode(token)
            decoded_dct_coeff = np.array(list(map(ord, decoded_tokens))) + self.min_token
            want = self.time_horizon * self.action_dim
            if decoded_dct_coeff.size < want:
                decoded_dct_coeff = np.pad(decoded_dct_coeff, (0, want - decoded_dct_coeff.size))
            elif decoded_dct_coeff.size > want:
                decoded_dct_coeff = decoded_dct_coeff[:want]
            decoded_dct_coeff = decoded_dct_coeff.reshape(-1, self.action_dim)
        except Exception as e:  # noqa: BLE001 - mirror upstream: never crash on bad tokens
            print(f"Error decoding tokens: {e}")
            print(f"Tokens: {token}")
            decoded_dct_coeff = np.zeros((self.time_horizon, self.action_dim))
        decoded_actions.append(idct(decoded_dct_coeff / self.scale, axis=0, norm="ortho"))
    return np.stack(decoded_actions)


class FastActionTokenizer:
    def __init__(
        self,
        pretrained: str | Path | None = None,
        time_horizon: int | None = None,
        action_dim: int | None = None,
    ):
        from transformers import AutoProcessor

        self.path = resolve_pretrained(pretrained)
        try:
            self.processor = AutoProcessor.from_pretrained(str(self.path), trust_remote_code=True)
        except ValueError:
            # transformers 5.x: the processor loader no longer hands tokenizer.json to
            # PreTrainedTokenizerFast ("Couldn't instantiate the backend tokenizer") —
            # assemble the pieces explicitly from the saved configs.
            import json

            from transformers import PreTrainedTokenizerFast
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cfg = json.loads((self.path / "processor_config.json").read_text())
            proc_cls = get_class_from_dynamic_module(
                cfg["auto_map"]["AutoProcessor"], str(self.path)
            )
            bpe = PreTrainedTokenizerFast(tokenizer_file=str(self.path / "tokenizer.json"))
            self.processor = proc_cls(
                bpe,
                scale=cfg.get("scale", 10),
                vocab_size=cfg.get("vocab_size", 2048),
                min_token=cfg.get("min_token", 0),
                action_dim=cfg.get("action_dim"),
                time_horizon=cfg.get("time_horizon"),
            )
        if time_horizon is not None:
            self.processor.time_horizon = time_horizon
        if action_dim is not None:
            self.processor.action_dim = action_dim

    @classmethod
    def fit(
        cls,
        action_chunks: np.ndarray,
        *,
        scale: float = 10,
        vocab_size: int = 2048,
        time_horizon: int,
        action_dim: int,
    ) -> "FastActionTokenizer":
        """Fit a NEW tokenizer (official base's DCT+BPE ``fit``) on ``(N, H, D)``
        NORMALIZED action chunks — the same distribution training feeds the model."""
        from transformers import AutoProcessor

        base = AutoProcessor.from_pretrained(str(resolve_pretrained(None)), trust_remote_code=True)
        fitted = base.fit(
            np.asarray(action_chunks, dtype=np.float64),
            scale=scale, vocab_size=vocab_size,
            time_horizon=time_horizon, action_dim=action_dim,
        )
        obj = cls.__new__(cls)
        obj.path = None
        obj.processor = fitted
        return obj

    def save(self, out_dir: str | Path) -> Path:
        """save_pretrained + the processor code copy AutoProcessor needs to reload it
        (taken pristine from the submodule; the length fix stays runtime-bound)."""
        import shutil

        out_dir = Path(out_dir)
        self.processor.save_pretrained(str(out_dir))
        shutil.copyfile(
            resolve_pretrained(None) / "processing_action_tokenizer.py",
            out_dir / "processing_action_tokenizer.py",
        )
        self.path = out_dir
        return out_dir

    def encode(self, actions: np.ndarray) -> list[list[int]]:
        """``(B, H, D)`` or ``(H, D)`` normalized actions -> per-sample BPE token lists."""
        return self.processor(np.asarray(actions, dtype=np.float64))

    def decode(
        self, tokens: list[list[int]],
        time_horizon: int | None = None, action_dim: int | None = None,
    ) -> np.ndarray:
        """Token lists -> ``(B, H, D)`` actions (zeros for undecodable samples).
        """
        return _patched_decode(
            self.processor, tokens, time_horizon=time_horizon, action_dim=action_dim
        )

    @property
    def vocab_size(self) -> int:
        return int(self.processor.vocab_size)
