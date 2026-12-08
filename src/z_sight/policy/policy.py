"""Policy class for inference.

``Policy`` wraps a model wrapper (``ZSightWrapper``)
and its processor to provide a single ``infer(obs)`` entry point that:

1. Builds a ``VLAStepData`` from the live observation (inserting dummy zero
   actions derived from per-key action statistics).
2. Runs the processor (normalise + tokenise) and collates the single step into
   a batch of size 1.
3. Calls ``wrapper.predict(batch)`` — which runs ``to_model_input`` + device
   move internally.
4. Decodes the raw action tensor back to a per-key dict with
   ``processor.decode_action``.

Live-obs format note:
- ``obs["states"]`` is expected as ``{key: np.ndarray of shape (dim,)}``,
  i.e. one state vector per joint group (same as training fixtures).
- ``obs["images"]`` is ``{view_name: np.ndarray HWC uint8}``.
- On a real robot, state may arrive as a flat array; a per-key adapter is a
  noted follow-up (not implemented here).
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from typing import Any

import numpy as np
import torch

from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
from z_sight.data.gr00t.types import ModalityConfig, MessageType, VLAStepData

logger = logging.getLogger(__name__)

COMPILE_MODES = (
    "auto", "off", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs",
    # "graph": no torch.compile; the eager kernels (for z_sight: the training-side fla
    # DeltaNet kernels) are replayed from manually captured CUDA graphs. Numerically
    # the eager/training path (bit-identical to eager), z_sight-only for now.
    "graph",
)


def _drop_stale_config_fields(cfg_dict: dict, lc_cls: type) -> dict:
    """Ignore obsolete saved fields during inference; experiment configs stay strict.

    Checkpoint metadata outlives config fields, including training-only options.
    Warn when dropping them and leave the saved dictionary unchanged.
    """
    cfg_dict = dict(cfg_dict)
    for section in ("model", "data", "train"):
        values = cfg_dict.get(section)
        field = lc_cls.model_fields.get(section)
        known = getattr(getattr(field, "annotation", None), "model_fields", None)
        if not isinstance(values, dict) or not known:
            continue
        stale = sorted(set(values) - set(known))
        if stale:
            logger.warning(
                "Checkpoint config carries obsolete %s fields: %s. "
                "Ignoring them for inference; the current config defaults apply.",
                section, stale,
            )
            cfg_dict[section] = {k: v for k, v in values.items() if k in known}
    return cfg_dict


class Policy:
    """Inference wrapper around a model wrapper.

    Parameters
    ----------
    model:
        An initialised model wrapper (``ZSightWrapper``) that exposes ``.processor`` and ``.predict(batch)``.
    embodiment_tag:
        Embodiment tag for the live robot (used to look up action statistics
        for dummy-action creation and for ``decode_action``).
    num_steps:
        Flow-matching denoising steps passed to ``model.predict`` when the method
        accepts a ``num_steps`` parameter; ignored otherwise.
    """

    def __init__(
        self,
        model: Any,
        embodiment_tag: EmbodimentTag = EmbodimentTag.NEW_EMBODIMENT,
        num_steps: int = 10,
    ) -> None:
        self.model = model
        self.processor = model.processor
        # Serving must use deterministic (eval) preprocessing — no train-time
        # augmentation: eval() routes processor(...) to its eval chain.
        if hasattr(self.processor, "eval"):
            self.processor.eval()
        self.embodiment_tag = embodiment_tag
        self.num_steps = num_steps
        self.checkpoint_load_keys: dict[str, list[str]] | None = None
        # Pre-resolve whether model.predict accepts num_steps to avoid
        # TypeError masking the deliberate NotImplementedError on deferred models.
        self._predict_accepts_num_steps: bool = (
            "num_steps" in inspect.signature(model.predict).parameters
        )
        self._amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
            getattr(getattr(model, "train_cfg", None), "mixed_precision", None)
        )
        self.model.model.eval()  

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _action_modality(self, emb: EmbodimentTag) -> "ModalityConfig":
        """The action ModalityConfig for *emb* (keys + horizon)."""
        return self.processor.get_modality_configs()[emb.value]["action"]

    def _dummy_actions(self, emb: EmbodimentTag) -> dict[str, np.ndarray]:
        """Zero-filled action arrays with correct per-key dims + horizon for *emb*.

        Keys come from the processor's modality config (not hardcoded G1 keys);
        per-key dims come from the q01 stat length; horizon from the action
        modality's delta_indices — so this works for any embodiment.
        """
        action_mc = self._action_modality(emb)
        horizon = len(action_mc.delta_indices)
        actions: dict[str, np.ndarray] = {}
        for k in action_mc.modality_keys:
            q01 = self.processor._stat(emb.value, "action", k, "q01")
            dim = int(np.asarray(q01).reshape(-1).shape[0])
            actions[k] = np.zeros((horizon, dim), dtype=np.float32)
        return actions

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    def infer(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run inference for a single live observation.

        Parameters
        ----------
        obs:
            Dict with keys:
            - ``"images"``: ``{view_name: np.ndarray (H, W, 3) uint8}``
            - ``"states"``: ``{state_key: np.ndarray (dim,) float32}``
            - ``"text"`` (optional): task description string
            - ``"embodiment_tag"`` (optional): name/value selecting which
              embodiment's action keys + stats to use (a multi-embodiment
              checkpoint stores all of them). Defaults to ``self.embodiment_tag``.

        Returns
        -------
        dict[str, np.ndarray]
            Per-key decoded action arrays with shape ``(action_horizon, dim_k)``
            and values in the original (un-normalised) action space.
        """
        batch, emb, step = self.preprocess(obs)
        raw_actions = self.predict_batch(batch)
        # raw_actions: (1, action_horizon, action_dim)

        # 5. Decode per-key (using the same per-request embodiment tag). Pass the
        # live state so relative-EEF embodiments can un-relativize back to absolute
        # (no-op / ignored for absolute-action embodiments).
        raw_np = raw_actions[0].cpu().numpy()  # (action_horizon, action_dim)
        decoded = self.processor.decode_action(raw_np, emb, state=step.states)

        return decoded

    def preprocess(self, obs: dict[str, Any]) -> tuple[dict, EmbodimentTag, VLAStepData]:
        """Steps 0-3 of :meth:`infer`: live obs -> collated batch of size 1.

        Returns the batch, the resolved embodiment tag and the ``VLAStepData`` (its
        ``states`` are needed to decode relative actions). Exposed so callers can time
        or inspect the preprocessing separately from the model forward.
        """
        # 0. Resolve the per-request embodiment tag (client may send one).
        req_tag = obs.get("embodiment_tag")
        emb = EmbodimentTag.resolve(req_tag) if req_tag is not None else self.embodiment_tag

        # 1. Build images dict: view -> list[np.ndarray] (processor expects list).
        # Each camera may arrive as one frame (H,W,3) or a history stack — a list
        # of frames or a (T,H,W,3) array, oldest->newest
        def _as_frames(v):
            a = np.asarray(v, dtype=np.uint8)
            return list(a) if a.ndim == 4 else [a]

        images = {k: _as_frames(v) for k, v in obs["images"].items()}
        # Match the trained history length; repeat a single frame as at episode start.
        mcfg = getattr(getattr(self.model, "model", None), "config", None)
        hist = int(getattr(mcfg, "img_history_size", 1) or 1)
        if hist > 1:
            for k, frames in images.items():
                if len(frames) == 1:
                    if not getattr(self, "_warned_single_frame", False):
                        logger.warning(
                            "Policy.infer: model expects %d-frame video history per camera "
                            "(server_metadata['video_history']) but got 1 frame for %r; "
                            "tiling it %dx (== training's episode-start clamp). Send the "
                            "history stack for in-distribution inference.",
                            hist, k, hist,
                        )
                        self._warned_single_frame = True
                    images[k] = frames * hist
                elif len(frames) != hist:
                    raise ValueError(
                        f"Policy.infer: camera {k!r} got {len(frames)} frames; the model "
                        f"expects {hist} (oldest->newest) or a single current frame."
                    )

        # 2. Build VLAStepData with dummy zero actions
        step = VLAStepData(
            images=images,
            states={k: np.asarray(v, dtype=np.float32) for k, v in obs["states"].items()},
            actions=self._dummy_actions(emb),
            text=obs.get("text", ""),
            embodiment=emb,
        )

        # 3. Run processor -> collate into batch of size 1
        processed = self.processor(
            [{"type": MessageType.EPISODE_STEP.value, "content": step}]
        )
        batch = self.processor.collator([processed])
        return batch, emb, step

    def predict_batch(self, batch: dict) -> torch.Tensor:
        """Step 4 of :meth:`infer`: collated batch -> raw normalized action chunk
        ``(B, action_horizon, action_dim)`` (Observation -> sample_actions under the
        training autocast)."""
        # Pass num_steps only when the model's predict supports it.
        dev = self.model.device
        amp = (
            torch.autocast(dev.type, dtype=self._amp_dtype)
            if self._amp_dtype is not None and dev.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp:
            if self._predict_accepts_num_steps:
                raw_actions: torch.Tensor = self.model.predict(batch, num_steps=self.num_steps)
            else:
                raw_actions = self.model.predict(batch)
        return raw_actions

    def warmup(self, *, image_size: "int | tuple[int, int]" = 256, iterations: int = 2) -> None:
        """Exercise configured camera/state shapes before accepting client requests.

        Use stored state means and black images; preserve the caller's torch RNG.
        This warms compilation but does not measure task performance. ``image_size``
        is the raw camera frame size, one int (square) or ``(H, W)`` — pass the real
        camera resolution: compiled kernels and CUDA graphs are specialised per input
        shape, and a native-aspect model tokenizes 480x640 differently from a square.
        """
        h, w = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        if h <= 0 or w <= 0 or iterations <= 0:
            raise ValueError("warmup image_size and iterations must be positive")
        configs = self.processor.get_modality_configs()
        tag_value = self.embodiment_tag.value
        tags = [tag_value] if tag_value in configs else list(configs)
        stats = self.processor.statistics or {}
        devices = [self.model.device] if self.model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            for tag in tags:
                mc = configs[tag]
                history = list(mc["video"].delta_indices).index(0) + 1
                try:
                    states = {
                        key: np.asarray(stats[tag]["state"][key]["mean"], dtype=np.float32)
                        for key in mc["state"].modality_keys
                    }
                except KeyError as exc:
                    raise ValueError(f"Warmup requires saved state statistics for {tag}") from exc
                obs = {
                    "images": {
                        key: np.zeros((history, h, w, 3), dtype=np.uint8)
                        for key in mc["video"].modality_keys
                    },
                    "states": states,
                    "text": "Perform the default behavior.",
                    "embodiment_tag": tag,
                }
                logger.info("Warming policy for %s; compilation may take several minutes", tag)
                for _ in range(iterations):
                    self.infer(obs)
            if devices:
                torch.cuda.synchronize(self.model.device)
        logger.info("Policy warmup complete")

    def server_metadata(self) -> dict:
        """Describe the obs/action contract for robot clients.

        Sent to the client on connect (see ``WebsocketPolicyServer``) so the robot
        knows, per embodiment, the camera view names, the state/action keys (+dims),
        and the action horizon — without reading the training config or dataset.

        Returns ``{}`` if the processor doesn't expose modality configs.
        """
        proc = getattr(self, "processor", None)
        get_cfgs = getattr(proc, "get_modality_configs", None)
        if get_cfgs is None:
            return {}
        try:
            cfgs = get_cfgs()
        except Exception:
            return {}
        stats = getattr(proc, "statistics", None) or {}

        def _dim(emb: str, modality: str, key: str):
            grp = stats.get(emb, {}).get(modality, {}).get(key)
            if not grp:
                return None
            arr = np.asarray(next(iter(grp.values())))
            return int(arr.shape[-1]) if arr.ndim else int(arr.size)

        embodiments: dict = {}
        for emb, mc in cfgs.items():
            entry: dict = {}
            if "video" in mc:
                entry["image_keys"] = list(mc["video"].modality_keys)
            for modality in ("state", "action"):
                if modality in mc:
                    entry[f"{modality}_keys"] = {
                        k: _dim(emb, modality, k) for k in mc[modality].modality_keys
                    }
            if "action" in mc:
                entry["action_horizon"] = len(mc["action"].delta_indices)
            embodiments[emb] = entry

        default = self.embodiment_tag.value if self.embodiment_tag is not None else None
        # Video-history contract. Models trained with img_history_size H > 1 saw a
        # stack of H past frames per camera at temporal stride S (in env steps at the
        # dataset fps); a client that sends only the current frame puts the model
        # out of distribution. Frames expected oldest->newest at offsets
        # [-(H-1)*S, ..., -S, 0]; clamp to the first frame at episode start (the
        # training loader clamps window indices identically — shard_cache.get_window).
        mcfg = getattr(getattr(self.model, "model", None), "config", None)
        hist_frames = int(getattr(mcfg, "img_history_size", 1) or 1)
        hist_stride = int(getattr(mcfg, "vision_expert_stride", 1) or 1)
        return {
            "embodiments": embodiments,
            "default_embodiment": default,
            "video_history": {"frames": hist_frames, "stride_steps": hist_stride},
            "image": {"dtype": "uint8", "layout": "HWC", "channels": "RGB"},
            "state": {"dtype": "float32"},
            "action": {
                "dtype": "float32",
                "shape": "(action_horizon, dim_per_key)",
                "space": "unnormalized",
            },
        }

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str,
        *,
        embodiment_tag: "EmbodimentTag | None" = None,
        num_steps: int = 10,
        device: str = "cuda",
        compile_mode: str = "auto",
    ) -> "Policy":
        """Rebuild a ready-to-serve Policy from a training checkpoint directory.

        Single source of truth: reads the saved ``metadata.pt`` config, rebuilds the
        model + processor through the SAME registry/factories used in training, loads
        ``model.safetensors`` weights, and restores ``norm_stats.pt`` into the
        processor via ``set_statistics`` — so serving normalization == training
        normalization by construction (no second copy of the stats logic).

        ``compile_mode="auto"`` uses the model's default inference setting; ``"off"``
        requests eager execution. Other values override a saved compile mode.
        Call ``warmup`` before serving to keep compilation out of the first request.
        """
        from pathlib import Path

        import safetensors.torch

        from z_sight.config.registry import get_baseline

        ckpt = Path(ckpt_dir)
        meta = torch.load(ckpt / "metadata.pt", map_location="cpu", weights_only=False)
        cfg_dict = meta["config"]

        spec = get_baseline(cfg_dict["name"])
        from z_sight.config.config import LaunchConfig

        lc_cls = spec.launch_config_cls or LaunchConfig
        cfg_dict = _drop_stale_config_fields(cfg_dict, lc_cls)
        launch = lc_cls(**cfg_dict)

        model_cfg = launch.model
        wrapper = cls._build_wrapper(
            spec, model_cfg, launch, device=device, compile_mode=compile_mode,
        )
        processor = wrapper.processor

        missing, unexpected = safetensors.torch.load_model(
            wrapper.model, str(ckpt / "model.safetensors"), strict=False
        )
        # safetensors may return these as sets; sort to a list before slicing.
        missing, unexpected = sorted(missing), sorted(unexpected)
        if missing or unexpected:
            import warnings

            warnings.warn(
                f"Policy.from_checkpoint({ckpt}): {len(missing)} missing / "
                f"{len(unexpected)} unexpected weight keys (loaded strict=False). "
                f"missing[:5]={missing[:5]} unexpected[:5]={unexpected[:5]}",
                stacklevel=2,
            )
        wrapper.model.to(device)

        stats_path = ckpt / "norm_stats.pt"
        if stats_path.exists():
            stats = torch.load(stats_path, map_location="cpu", weights_only=False)
            processor.set_statistics(stats, override=True)
        else:
            import warnings

            warnings.warn(
                f"Policy.from_checkpoint({ckpt}): no norm_stats.pt found; the processor "
                f"will use default statistics and inference normalization may be wrong.",
                stacklevel=2,
            )

        print("Done model loading")

        tag = embodiment_tag or EmbodimentTag.NEW_EMBODIMENT
        policy = cls(wrapper, embodiment_tag=tag, num_steps=num_steps)
        policy.checkpoint_load_keys = {"missing": missing, "unexpected": unexpected}
        return policy

    @classmethod
    def from_launch_config(
        cls,
        launch: Any,
        *,
        embodiment_tag: "EmbodimentTag | None" = None,
        num_steps: int = 10,
        device: str = "cuda",
        compile_mode: str = "auto",
        pretrained_weights: bool = True,
    ) -> "Policy":
        """Build a Policy straight from an experiment ``LaunchConfig`` (no checkpoint).

        Same registry/factories and compile-mode handling as :meth:`from_checkpoint`,
        for callers that have a config but no trained checkpoint (speed benchmarks,
        smoke tests). The processor carries NO normalization statistics: call
        ``policy.processor.set_statistics(...)`` before ``infer``.

        ``pretrained_weights=False`` drops ``pytorch_weight_path`` and ``load_pretrained``
        (where the model config has them) so the build never touches the weights hub and
        every parameter keeps its random build init.
        """
        from z_sight.config.registry import get_baseline

        spec = get_baseline(launch.name)
        model_cfg = launch.model
        if not pretrained_weights:
            fields = type(model_cfg).model_fields
            updates = {}
            if "pytorch_weight_path" in fields and getattr(model_cfg, "pytorch_weight_path", None) is not None:
                updates["pytorch_weight_path"] = None
            if "load_pretrained" in fields and getattr(model_cfg, "load_pretrained", False):
                updates["load_pretrained"] = False
            if updates:
                model_cfg = model_cfg.model_copy(update=updates)
        wrapper = cls._build_wrapper(
            spec, model_cfg, launch, device=device, compile_mode=compile_mode,
        )
        wrapper.model.to(device)
        tag = embodiment_tag or EmbodimentTag.NEW_EMBODIMENT
        return cls(wrapper, embodiment_tag=tag, num_steps=num_steps)

    @staticmethod
    def _build_wrapper(spec: Any, model_cfg: Any, launch: Any, *, device: str, compile_mode: str) -> Any:
        """Resolve the inference compile mode, then build model + processor + wrapper
        (on CPU; the caller moves the model). Shared by ``from_checkpoint`` and
        ``from_launch_config``."""
        if compile_mode not in COMPILE_MODES:
            raise ValueError(f"Unknown compile_mode {compile_mode!r}; choose from {COMPILE_MODES}")
        if spec.prepare_inference_config is not None:
            model_cfg = spec.prepare_inference_config(
                model_cfg, device=device, compile_mode=compile_mode,
            )
        elif compile_mode == "graph":
            raise ValueError(f"{spec.name} does not support compile_mode='graph'")
        elif compile_mode != "auto":
            if "pytorch_compile_mode" in type(model_cfg).model_fields:
                model_cfg = model_cfg.model_copy(update={
                    "pytorch_compile_mode": None if compile_mode == "off" else compile_mode,
                })
            elif compile_mode != "off":
                raise ValueError(f"{spec.name} does not support a compile-mode override")

        model_nn = spec.build_model(model_cfg)
        processor = spec.build_processor(model_cfg, launch.data)
        return spec.wrapper_cls(model_nn, processor, launch.train)
