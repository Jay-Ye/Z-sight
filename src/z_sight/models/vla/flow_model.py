"""ZSightModel — Qwen MoT VLA.

Flow-matching action expert + JiT foresight (vision) expert, with the prefix /
attention provided by :class:`~z_sight.models.vla.qwen_pytorch.QwenWithExpertModel`.

Action expert (flow matching, adaRMS time-cond) + optional vision expert (predicts future
Qwen-ViT latents). The prompt is native Qwen chat format (image placeholders + causal prefix); its positions
come from ``get_rope_index`` (2D M-RoPE for image tokens), and view/suffix tokens continue
with sequential text-style positions.

Stream layout: physical order ``[prefix | view | action]``; the view
stream opens its own attention block (sees prefix + itself, blind to actions) and the
action stream sees everything. Knowledge insulation lives in
:class:`~z_sight.models.vla.qwen_pytorch.QwenWithExpertModel`.
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from z_sight.data.view_roles import VIEW_ROLE_VOCAB_SIZE
from z_sight.models.vla.nn_utils import (
    ViewProjectionOut,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    sample_beta,
)
from z_sight.models.vla.backbones.base import build_backbone
from z_sight.models.vla.serve_graph import CudaGraphRunner, tensor_signature


def apply_state_dropout(
    state_emb: torch.Tensor, p: float, training: bool, null_token: torch.Tensor | None = None
) -> torch.Tensor:
    """Train-only, per-example dropout of the whole projected state ``(B, D)``.

    A dropped row becomes zeros (projection bias included), or the learned ``null_token``
    ``(D,)`` when one is given (psi0's ``--model.state-null-token``). Kept rows are not rescaled.
    """
    if not training or p <= 0.0:
        return state_emb
    keep = torch.rand(state_emb.shape[0], 1, device=state_emb.device) >= p
    if null_token is None:
        return state_emb * keep.to(state_emb.dtype)
    null = null_token.to(state_emb.dtype).unsqueeze(0).expand_as(state_emb)
    return torch.where(keep, state_emb, null)


@dataclasses.dataclass
class PrefixLayout:
    """Host-side facts of one observation's prompt, for sync-free serving.

    Everything the prefix pass derives from tensor VALUES (placeholder positions, the
    uniform-grid checks, camera validity, the M-RoPE positions from ``get_rope_index``)
    is computed once per distinct prompt from the CPU batch (``ZSightModel.prefix_layout``),
    so the device pass never calls ``.item()``/``.tolist()``/``bool(tensor)`` — the
    prerequisite for replaying it from a CUDA graph. ``struct_key`` is the prompt
    STRUCTURE the captured graph is specialised on (shapes, placeholder positions,
    grids, camera validity); ``prefix_pos``/``next_pos`` vary with the task text and are
    graph inputs. Training never builds one (every ``layout=None`` path is the original code).
    """

    keys: list[str]                       # cameras in role order
    grid_key: dict[str, tuple]            # cam -> (rows, t, h, w)
    merged_per_frame: int
    img_counts: list[int]                 # image tokens per camera in the prompt
    cam_all_valid: dict[str, bool]
    img_pos: torch.Tensor                 # (N_img,) long CPU: placeholder positions (row 0)
    prefix_pos: torch.Tensor              # (3, B, L) long CPU
    next_pos: torch.Tensor                # (B,) long CPU
    struct_key: tuple
    strip_fast_span: bool = False
    _dev: dict = dataclasses.field(default_factory=dict, repr=False)

    def on(self, device) -> dict[str, torch.Tensor]:
        """Device copies of the tensor fields (cached per device)."""
        d = self._dev.get(str(device))
        if d is None:
            d = {n: getattr(self, n).to(device) for n in ("img_pos", "prefix_pos", "next_pos")}
            self._dev[str(device)] = d
        return d


class ZSightModel(nn.Module):
    # Template-method hook. The flow-matching model owns an action
    # expert; the fast subclass (``fast_model.ZSightFastModel``) sets this False
    _with_action_expert: bool = True

    def __init__(self, config, hf_config=None, state_token_id: int | None = None):
        super().__init__()
        self.config = config
        self.qwen = build_backbone(config, hf_config=hf_config)
        # Continuous-state placeholder id, resolved from the family tokenizer by the
        # wrapper (ids differ across Qwen families; never hardcode).
        self._state_token_id = state_token_id
        if config.image_size % self.qwen.patch_multiple != 0:
            raise ValueError(
                f"image_size ({config.image_size}) must be divisible by "
                f"{self.qwen.patch_multiple} (this family's ViT patch * spatial merge)."
            )

        W = self.qwen.action_width
        # state_input="discrete" (default): state text in the prompt.
        # "continuous": linear projection to the BACKBONE width, scattered
        # into the prompt's placeholder token (see embed_prefix) — a prefix module, so
        # it exists for both flow and fast. The suffix carries actions only either way.
        self._state_input = getattr(config, "state_input", "discrete")
        # Learned replacement for dropped states (see apply_state_dropout), None when off;
        # zeros-init so a warm start that lacks it (init_from strict=False) equals zeroing.
        self.register_parameter("state_null_token", None)
        if self._state_input == "continuous":
            state_dim = config.state_dim or config.action_dim
            self.state_proj = nn.Linear(state_dim, self.qwen.prefix_hidden)
            if config.state_null_token:
                self.state_null_token = nn.Parameter(torch.zeros(self.qwen.prefix_hidden))
        if self._with_action_expert:
            self.action_in_proj = nn.Linear(config.action_dim, W)
            self.action_out_proj = nn.Linear(W, config.action_dim)
            # time -> adaRMS conditioning (silu MLP).
            self.time_mlp_in = nn.Linear(W, W)
            self.time_mlp_out = nn.Linear(W, W)

        # per-camera role embedding (shared by prefix + view stream); dim = prefix hidden.
        role_dim = self.qwen.prefix_hidden
        self.view_role_emb = nn.Embedding(VIEW_ROLE_VOCAB_SIZE, role_dim)
        nn.init.zeros_(self.view_role_emb.weight)

        self.vision_ema = None  # optional, set by the wrapper
        self._use_vision_expert = config.use_vision_expert
        self._use_frame_cond = False
        self._view_target_norm = getattr(config, "vision_expert_target_norm", "none")

        # MEM dense short-term video encoder (factorized space-time attention injected
        # into the Qwen ViT). Owns no parameters — it borrows the tower's weights.
        self._use_mem_video_encoder = getattr(config, "use_mem_video_encoder", False)
        self._mem_target_frame_index = getattr(config, "mem_video_target_frame_index", None)
        self.mem_video_encoder = (
            self.qwen.build_mem_video_encoder(
                getattr(config, "mem_video_temporal_stride", 4),
                getattr(config, "mem_video_rope_theta", 10000.0),
            )
            if self._use_mem_video_encoder
            else None
        )

        if config.use_vision_expert:
            vw = self.qwen.vision_width
            # Flow-matching target space = the ViT merged-token space (out_hidden); a
            # narrow expert (vw < out_hidden) is bridged by view_in_proj/view_out_proj,
            # exactly like the action expert's action_in/out_proj.
            gt_dim = self.qwen.out_hidden
            num_future_frames = config.action_horizon // config.vision_expert_stride
            # target=-1 => the vision expert predicts only the furthest future frame
            self._predict_single_future = (
                self._use_mem_video_encoder and self._mem_target_frame_index == -1
            )
            self._num_view_frames = 1 if self._predict_single_future else num_future_frames
            self._vision_width = vw
            self._view_gt_dim = gt_dim

            # Conditional sharing: reuse the prefix role table when the
            # expert width matches it; otherwise the view stream gets its own zero-init
            # table at vw (the shared table can't be added to narrower tokens).
            self._view_role_shared = vw == role_dim
            if not self._view_role_shared:
                self.view_stream_role_emb = nn.Embedding(VIEW_ROLE_VOCAB_SIZE, vw)
                nn.init.zeros_(self.view_stream_role_emb.weight)

            self.view_in_proj = nn.Linear(gt_dim, vw)
            self.view_frame_pos = nn.Parameter(torch.randn(self._num_view_frames, 1, 1, vw) * 0.02)
            self.time_mlp_in_view = nn.Linear(vw, vw)
            self.time_mlp_out_view = nn.Linear(vw, vw)
            self.view_out_proj = ViewProjectionOut(hidden=vw, cond_dim=vw, out_dim=gt_dim)
            self.view_norm_q = nn.RMSNorm(self.qwen.head_dim, eps=1e-6)
            self.view_norm_k = nn.RMSNorm(self.qwen.head_dim, eps=1e-6)
            self._use_frame_cond = getattr(config, "vision_expert_frame_cond", False)
            if self._use_frame_cond:
                self.view_cond_proj = nn.Linear(gt_dim, vw)
                nn.init.zeros_(self.view_cond_proj.weight)
                nn.init.zeros_(self.view_cond_proj.bias)

        self._compute_dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
        self.gradient_checkpointing_enabled = False

        # Compile the per-step denoisers (the prefix-once setup stays eager since it runs
        # once per call and contains get_rope_index's data-dependent indexing). 
        if config.pytorch_compile_mode is not None and self.mem_video_encoder is not None:
            self.mem_video_encoder.compile_mode = "default"

        if config.pytorch_compile_mode is not None and self._with_action_expert:
            torch.set_float32_matmul_precision("high")
            # dynamic=False: serving shapes are static per embodiment; a second shape
            # recompiles statically instead of silently switching to dynamic-shape
            # kernels (slower, and no longer the code path that was benchmarked).
            self._denoise_action = torch.compile(
                self._denoise_action, mode=config.pytorch_compile_mode, dynamic=False
            )
            if config.use_vision_expert:
                self._denoise_joint = torch.compile(
                    self._denoise_joint, mode=config.pytorch_compile_mode, dynamic=False
                )

        # Serving fast path (see PrefixLayout / serve_graph.py). Off unless the config was
        # resolved for inference (prepare_inference_config), so training/validation are
        # untouched.
        self._serve_graph_on = bool(getattr(config, "serve_prefix_graph", None))
        self._prefix_graph = CudaGraphRunner("z_sight.prefix") if self._serve_graph_on else None
        if self.mem_video_encoder is not None:
            self.mem_video_encoder.serve_static = self._serve_graph_on
        # The eager denoise step under a manual CUDA graph (compile_mode="graph"): only
        # when nothing is torch.compiled, otherwise the compiled step owns its graphs.
        step_graph_on = (
            bool(getattr(config, "serve_step_graph", None)) and config.pytorch_compile_mode is None
        )
        self._step_graph = CudaGraphRunner("z_sight.denoise", warmup_iters=3) if step_graph_on else None
        self._layout_cache: dict = {}
        self._schedule_cache: dict = {}
        # Constant AR mask of the action suffix ([1, 0, 0, ...]) as a non-persistent
        # buffer: built once here (NOT inside the compiled / captured step, where a
        # lazily created tensor would become a graph output that later runs overwrite),
        # moves with the module, absent from checkpoints.
        if self._with_action_expert:
            self.register_buffer(
                "_suffix_att",
                torch.tensor([1] + [0] * (config.action_horizon - 1), dtype=torch.bool),
                persistent=False,
            )

    def on_init_from(self, missing_keys) -> list[str] | None:
        """Post-load hook for the trainer's ``--init_from`` weights-only warm start.

        Called after a strict=False checkpoint load with the keys the checkpoint
        did not cover. Re-seed missing vision expert / EMA weights from the loaded
        backbone: their build-time copies still contain the HF base weights when
        chaining a "fast" pretrain into "flow_fast".
        Returns log lines for the trainer.
        """
        notes = []
        if (
            self._use_vision_expert
            and any(".vision_expert." in k for k in missing_keys)
        ):
            self.qwen.init_vision_from_backbone()
            notes.append("re-seeded vision expert from the loaded backbone")
        if self.vision_ema is not None and any(k.startswith("vision_ema.") for k in missing_keys):
            self.vision_ema.visual.load_state_dict(self.qwen.prefix.model.visual.state_dict())
            notes.append("re-seeded vision EMA from the loaded backbone")
        return notes or None

    # gradient checkpointing
    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing_enabled = True
        self.qwen.gradient_checkpointing = True
        if self.mem_video_encoder is not None:
            self.mem_video_encoder.gradient_checkpointing = True
        else:
            # Without MEM the ViT runs through its own forward, which is only checkpointed
            # per block when the tower's native switch is on (MEM checkpoints its own loop).
            visual = getattr(getattr(getattr(self.qwen, "prefix", None), "model", None), "visual", None)
            if visual is not None and getattr(visual, "supports_gradient_checkpointing", False):
                visual.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing_enabled = False
        self.qwen.gradient_checkpointing = False
        if self.mem_video_encoder is not None:
            self.mem_video_encoder.gradient_checkpointing = False
        else:
            visual = getattr(getattr(getattr(self.qwen, "prefix", None), "model", None), "visual", None)
            if visual is not None and getattr(visual, "supports_gradient_checkpointing", False):
                visual.gradient_checkpointing_disable()

    # ------------------------------------------------------------------ #
    def _ordered_keys(self, obs):
        keys = list(obs.pixel_values)
        roles = obs.image_roles
        if roles is None:
            return sorted(keys)
        return sorted(keys, key=lambda k: int(torch.as_tensor(roles[k]).reshape(-1)[0]))

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0, 
            std=1.0, 
            size=shape, 
            dtype=torch.float32, 
            device=device)

    def sample_view_sigma(self, bsize, device, action_time=None):
        """Training noise level of the view stream, (B,) float32 (see
        ``ZSightConfig.view_noise_coupling``). ``coupled`` returns the action's flow time
        (same convention: 1 = pure noise, matching the sampler's shared tau); ``coupled_floor``
        (alias ``floor``) draws independently and floors the result at the action's flow time, so
        the view is never cleaner than the action; the default ``independent`` draw consumes the
        RNG exactly as before."""
        coupling = getattr(self.config, "view_noise_coupling", "independent")
        if coupling == "floor":
            coupling = "coupled_floor"
        if coupling in ("coupled", "coupled_floor"):
            if action_time is None:
                raise ValueError(f"view_noise_coupling={coupling!r} needs the action flow time")
            t = action_time.detach().to(device=device, dtype=torch.float32).reshape(bsize)
            if coupling == "coupled":
                return t
        z = torch.randn(bsize, device=device, dtype=torch.float32)
        u = 1.0 - torch.sigmoid(z * 0.8 - 0.8)
        return torch.maximum(t, u) if coupling == "coupled_floor" else u

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device) * 0.999 + 0.001
        return time_beta.to(dtype=torch.float32, device=device)

    def _merged_per_frame(self, grid_thw) -> int:
        """Merged ViT tokens per frame, from a (..., 3) image grid (batch-uniform
        within an embodiment; exact for square and native-aspect inputs)."""
        g = grid_thw.reshape(-1, 3)[0]
        ms = self.qwen.spatial_merge
        return int(g[0]) * (int(g[1]) // ms) * (int(g[2]) // ms)

    def _encode_camera(self, pixel_values, grid_thw, vision_model=None, target_frame_index=None,
                       grid_key=None):
        """(B, T, P_raw, pd) + (B, T, 3) -> (B, x, P_merged, out_hidden) via Qwen ViT.

        ``x == T`` normally; with the MEM encoder and an integer ``target_frame_index``
        only that frame's tokens are returned (``x == 1``), still computed with full
        temporal context.

        The ViT casts pixel_values to its own dtype internally, so the returned features
        carry the backbone (bf16/float32) dtype. ``vision_model`` optionally routes through
        an EMA teacher (``self.vision_ema``) instead of the live tower.
        """
        B, T = pixel_values.shape[0], pixel_values.shape[1]
        flat = pixel_values.reshape(-1, pixel_values.shape[-1])   # (B*T*P_raw, pd)
        grid = grid_thw.reshape(-1, grid_thw.shape[-1])           # (B*T, 3)

        taps: list = []
        if self._use_mem_video_encoder:
            # MEM borrows the tower's weights; the EMA teacher exposes its copy as .visual.
            visual = vision_model.visual if vision_model is not None else self.qwen.prefix.model.visual
            out = self.mem_video_encoder(
                visual, flat, grid, num_frames=T, target_frame_index=target_frame_index,
                grid_key=grid_key,
            )                                                     # (B, x, P_merged, D)
            if isinstance(out, tuple):                            # Qwen3 MEM: (out, deepstack taps)
                out, taps = out
        elif hasattr(self.qwen, "embed_image_with_taps") and vision_model is None:
            feats, flat_taps = self.qwen.embed_image_with_taps(flat, grid)
            out = torch.stack(list(feats), dim=0).view(B, T, -1, self.qwen.out_hidden)
            taps = [ft.view(B, T, -1, ft.shape[-1]) for ft in flat_taps]
            if target_frame_index is not None:
                out = out[:, target_frame_index : target_frame_index + 1]
                taps = [ft[:, target_frame_index : target_frame_index + 1] for ft in taps]
        else:
            embed_image = (
                vision_model.get_image_features if vision_model is not None
                else self.qwen.embed_image
            )
            feats = embed_image(flat, grid)                       # sequence of B*T
            out = torch.stack(list(feats), dim=0).view(B, T, -1, self.qwen.out_hidden)
            if target_frame_index is not None:
                out = out[:, target_frame_index : target_frame_index + 1]

        # Guard the fixed-resolution invariant: every frame must yield a constant
        # merged-token count, and it must match the grid the transform shipped —
        # a drift here would silently corrupt the prefix layout / view-stream
        # factorization. Derived from the grid, so square and native-aspect inputs
        # are both covered.
        ms = self.qwen.spatial_merge
        if grid_key is not None:  # serving: the layout validated this grid on the host
            _, t, h, w = grid_key
            expected = t * (h // ms) * (w // ms)
            g = grid_key[1:]
        else:
            if not bool((grid == grid[0]).all()):
                raise ValueError(f"mixed image grids in one batch: {grid.unique(dim=0).tolist()}")
            g = grid[0]
            expected = int(g[0]) * (int(g[1]) // ms) * (int(g[2]) // ms)
        if out.shape[2] != expected:
            raise ValueError(
                f"Qwen-ViT produced {out.shape[2]} tokens, expected {expected} for "
                f"grid {g if grid_key is not None else g.tolist()} (merge {ms})."
            )
        return out, taps

    @staticmethod
    def _stack_cameras(pixel_values, grid_thw, keys):
        """``(B*Ncam, T, P_raw, pd)`` and ``(B*Ncam, T, 3)`` with the cameras stacked along
        the batch axis, camera-major in ``keys`` order, or None when a single camera or
        unequal camera grids make one tower call impossible. The MEM encoder treats batch
        rows as independent clips, so ``chunk(len(keys), dim=0)`` of its output is exactly
        the per-camera result."""
        if len(keys) < 2 or os.environ.get("ZSIGHT_STACK_CAMERAS", "1") == "0":
            return None
        pv = [pixel_values[k] for k in keys]
        grids = [grid_thw[k] for k in keys]
        if any(p.shape != pv[0].shape for p in pv) or any(g.shape != grids[0].shape for g in grids):
            return None
        g0 = grids[0].reshape(-1, 3)[0]
        if not all(bool((g.reshape(-1, 3) == g0).all()) for g in grids):
            return None
        return torch.cat(pv, dim=0), torch.cat(grids, dim=0)

    # ------------------------------------------------------------------ #
    def embed_prefix(self, obs, keys, return_view_cond=False, layout=None, img_pos=None):
        """Embed the chat-format prompt: token embeds with each camera's ViT tokens
        scattered into its ``<|image_pad|>`` placeholder positions (role order, matching
        the transform's vision-block order). The prefix attention is causal (att flag 1
        on every token), matching Qwen's pretrained decoder-only regime.
        With ``return_view_cond=True``, additionally returns the per-camera current-frame
        ViT tokens ``(B, Ncam, P, D)`` as detached float32, taken before the role embedding is added.
        """
        device = obs.state.device
        input_ids = obs.input_ids.to(device)
        B, L = input_ids.shape
        embs = self.qwen.embed_language_tokens(input_ids)

        img_embs, img_counts = [], []
        cam_taps: list[list] = []
        cam_feats = [] if return_view_cond else None
        target_frame = self._mem_target_frame_index if self._use_mem_video_encoder else None
        # Training: one tower call for all cameras (stacked along the batch axis) instead
        # of one call per camera; each 3-frame clip alone is too small to fill the GPU.
        batched = self._stack_cameras(obs.pixel_values, obs.image_grid_thw, keys) if layout is None else None
        if batched is not None:
            emb_all, taps_all = self._encode_camera(*batched, target_frame_index=target_frame)
            embs_by_cam = emb_all.chunk(len(keys), dim=0)
            taps_by_cam = [t.chunk(len(keys), dim=0) for t in taps_all]
        for ci, k in enumerate(keys):
            # With MEM the prefix carries the whole history window's tokens
            # (mem_video_target_frame_index=None) or just the current frame's, computed
            # with temporal context (-1). Without MEM there is only the current frame.
            if batched is not None:
                emb, taps = embs_by_cam[ci], [t[ci] for t in taps_by_cam]
            else:
                emb, taps = self._encode_camera(
                    obs.pixel_values[k], obs.image_grid_thw[k], target_frame_index=target_frame,
                    grid_key=layout.grid_key[k] if layout is not None else None,
                )                                                   # (B, x, P, D)
            if return_view_cond:
                cam_feats.append(self._norm_view_latents(emb[:, -1].detach().to(torch.float32)))
            b, x, p, d = emb.shape
            flat = emb.reshape(b, x * p, d)
            for ti, tap in enumerate(taps):                         # DeepStack (qwen3_vl only)
                if len(cam_taps) <= ti:
                    cam_taps.append([])
                cam_taps[ti].append(tap.reshape(b, x * p, tap.shape[-1]))
            role = obs.image_roles[k].to(device=device, dtype=torch.long)
            flat = flat + self.view_role_emb(role).to(flat.dtype)[:, None, :]
            img_embs.append(flat)
            img_counts.append(x * p)
        img_embs = torch.cat(img_embs, dim=1)                       # (B, N_img, D)

        is_img = input_ids == self.qwen.image_token_id              # (B, L)
        per_row = is_img.sum(dim=1)
        if layout is None and not bool((per_row == img_embs.shape[1]).all()):
            raise ValueError(
                f"prompt carries {per_row.tolist()} image placeholder tokens but the "
                f"cameras produced {img_embs.shape[1]}; transform/model frame counts disagree."
            )
        embs = embs.masked_scatter(is_img.unsqueeze(-1), img_embs.to(embs.dtype))
        if cam_taps and hasattr(self.qwen, "stash_deepstack"):
            # qwen3_vl: hand the per-tap visual features (camera order == scatter order)
            # + placeholder mask to the adapter for early-layer injection.
            self.qwen.stash_deepstack(
                [torch.cat(per_tap, dim=1) for per_tap in cam_taps], is_img
            )

        if self._state_input == "continuous":
            # Scatter the projected state into its placeholder token (same
            # mechanism as the image scatter). One token per (current) state; history
            # states would each get their own placeholder.
            if self._state_token_id is None:
                raise ValueError(
                    "state_input='continuous' requires state_token_id (resolved from the "
                    "family tokenizer by build_qwen_model)."
                )
            is_state = input_ids == self._state_token_id
            n_state = is_state.sum(dim=1)
            if layout is None and not bool((n_state == 1).all()):
                raise ValueError(
                    f"state_input='continuous' expects exactly 1 state placeholder per "
                    f"prompt, found {n_state.tolist()} — transform/model disagree."
                )
            state = obs.state
            if state.shape[-1] != self.state_proj.in_features:
                raise ValueError(
                    f"state_dim mismatch: config declares {self.state_proj.in_features} but "
                    f"the data produced {state.shape[-1]}-D state. Set model.state_dim to "
                    f"{state.shape[-1]} (the summed width of the embodiment's state_keys), "
                    f"or leave it None to fall back to action_dim."
                )
            state_emb = self.state_proj(state.to(torch.float32))    # (B, D_prefix)
            # Drop the whole state (zeros, or the learned null token) before the VLM spreads
            # it across the shared FAST / flow / vision prefix.
            state_emb = apply_state_dropout(
                state_emb, self.config.state_dropout_prob, self.training, self.state_null_token
            )
            embs = embs.masked_scatter(is_state.unsqueeze(-1), state_emb.to(embs.dtype))

        pad_masks = obs.attention_mask.to(device=device, dtype=torch.bool).clone()
        # Exclude a masked-out camera's placeholder tokens from attention. The prompt
        # layout is constant across the batch (fixed resolution + per-embodiment camera
        # set), so the spans come from row 0.
        if layout is None:
            img_pos = is_img[0].nonzero(as_tuple=True)[0]
        elif img_pos is None:
            img_pos = layout.on(device)["img_pos"]
        off = 0
        for k, n in zip(keys, img_counts):
            all_valid = (
                layout.cam_all_valid[k] if layout is not None
                else bool(obs.image_masks[k].to(device=device, dtype=torch.bool).all())
            )
            if not all_valid:
                m = obs.image_masks[k].to(device=device, dtype=torch.bool)
                pad_masks[:, img_pos[off:off + n]] &= m[:, None]
            off += n
        att_masks = torch.ones(B, L, dtype=torch.bool, device=device)
        if return_view_cond:
            view_cond = torch.stack(cam_feats, dim=1)                # (B, Ncam, P, D)
            return embs.to(self._compute_dtype), pad_masks, att_masks, view_cond
        return embs.to(self._compute_dtype), pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Actions-only suffix (state rides in the prefix in BOTH state modes)."""
        W = self.qwen.action_width
        device = timestep.device
        action_emb = self.action_in_proj(noisy_actions.to(torch.float32))
        # create_sinusoidal_pos_embedding computes in float64 for precision; cast to float32
        # for the (float32) head MLPs.
        time_emb = create_sinusoidal_pos_embedding(timestep, W, 4e-3, 4.0, device=device).to(torch.float32)
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time_emb))))
        embs = action_emb.to(self._compute_dtype)
        B, S = embs.shape[0], embs.shape[1]
        pad = torch.ones(B, S, dtype=torch.bool, device=device)
        # Constant AR mask ([1, 0, 0, ...]) from the module buffer (same values as the
        # per-call ``torch.tensor(...)`` it replaces; no pageable H2D copy, capture-safe).
        att = self._suffix_att
        if att.device != device:
            att = att.to(device)
        return embs, pad, att[None].expand(B, -1), cond

    def embed_view(self, noisy_view, num_cams, sigma_v, valid_mask, cam_role_ids, view_cond=None):
        B, S_v, D = noisy_view.shape
        if D != self._view_gt_dim:
            raise ValueError(f"noisy_view last dim {D} != view GT dim {self._view_gt_dim}")
        W = self._vision_width
        device = noisy_view.device
        h = self.view_in_proj(noisy_view)                        # gt_dim -> W
        Fc = self._num_view_frames
        N = S_v // (Fc * num_cams)
        h = h.view(B, Fc, num_cams, N, W)
        h = h + self.view_frame_pos.view(1, Fc, 1, 1, W).to(h.dtype)
        role_table = (
            self.view_role_emb if self._view_role_shared else self.view_stream_role_emb
        )
        role_emb = role_table(cam_role_ids).to(h.dtype)          # (B, Ncam, W)
        h = h + role_emb.view(B, 1, num_cams, 1, W)
        if view_cond is not None:
            c = self.view_cond_proj(view_cond.to(h.dtype))
            h = h + c.view(B, 1, num_cams, N, W)
        h = h.view(B, S_v, W)
        time_emb = create_sinusoidal_pos_embedding(sigma_v, W, 4e-3, 4.0, device=device).to(h.dtype)
        cond = F.silu(self.time_mlp_out_view(F.silu(self.time_mlp_in_view(time_emb))))
        if valid_mask is None:
            pad = torch.ones(B, S_v, dtype=torch.bool, device=device)
        else:
            pad = valid_mask.to(dtype=torch.bool, device=device)
        # AR-mask convention: 1 starts a new attention block.
        # With the physical order [prefix | view | action] this makes the view stream see
        # prefix + itself while staying blind to the action stream.
        att = torch.zeros(B, S_v, dtype=torch.bool, device=device)
        att[:, 0] = True
        return h.to(self._compute_dtype), pad, att, cond

    # ------------------------------------------------------------------ #
    def _prefix_positions(self, obs, keys, layout=None):
        """True 2D M-RoPE positions for the prompt via Qwen's ``get_rope_index``.

        Returns ``(pos (3, B, L), next_pos (B,))`` where ``next_pos`` is the first
        position available to the suffix/view streams (max prompt position + 1).
        With a ``layout`` the positions were computed on the host and are only moved.
        """
        device = obs.state.device
        if layout is not None:
            d = layout.on(device)
            return d["prefix_pos"], d["next_pos"]
        input_ids = obs.input_ids.to(device)
        grids = []
        for k in keys:
            g = obs.image_grid_thw[k].to(device)                    # (B, T, 3)
            x = (
                1 if (self._use_mem_video_encoder and self._mem_target_frame_index is not None)
                else g.shape[1]
            )
            grids.append(g[:, -x:])
        grid = torch.cat(grids, dim=1)                               # (B, n_blocks, 3) cam-major
        pos, deltas = self.qwen.prefix.model.get_rope_index(
            input_ids,
            image_grid_thw=grid.reshape(-1, 3),
            attention_mask=obs.attention_mask.to(device=device, dtype=torch.long),
        )
        next_pos = input_ids.shape[1] + deltas.reshape(-1)
        return pos.contiguous(), next_pos

    @staticmethod
    def _pos3d_after(next_pos, pad):
        """Sequential text-style positions for suffix/view tokens, starting at
        ``next_pos`` (broadcast to the 3 M-RoPE sections)."""
        pos = next_pos.view(-1, 1) + torch.cumsum(pad.long(), dim=1) - 1
        return pos[None].expand(3, -1, -1).contiguous()

    def _mask4d(self, att_2d):
        return torch.where(att_2d[:, None], 0.0, torch.finfo(torch.float32).min)

    @staticmethod
    def _reduce_action_loss(loss_action, action_pad_mask):
        """Masked mean over supervised elements.

        ``action_pad_mask``: (B, H) True=real / False=clamped tail, OR (B, H, D) per-dim
        (False also for invalid/sentinel values), or None. Masked elements are excluded
        from BOTH numerator and denominator so they never dilute the loss.
        """
        if action_pad_mask is None:
            return loss_action.mean()
        m = action_pad_mask.float()
        if m.dim() == loss_action.dim() - 1:  # (B, H) timestep mask, broadcast over dims
            m = m.unsqueeze(-1)
            return (loss_action * m).sum() / (m.sum().clamp_min(1.0) * loss_action.shape[-1])
        return (loss_action * m).sum() / m.sum().clamp_min(1.0)  # (B, H, D) per-dim mask

    # ------------------------------------------------------------------ #
    def forward(self, obs, actions, noise=None, time=None):
        keys = self._ordered_keys(obs)
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        view_cond = None
        if self._use_vision_expert:
            prefix_embs, prefix_pad, prefix_att, view_cond = self.embed_prefix(
                obs, keys, return_view_cond=True
            )
        else:
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(obs, keys)
        suffix_embs, suffix_pad, suffix_att, cond = self.embed_suffix(x_t, time)

        if self._use_vision_expert and obs.future_pixel_values is not None:
            return self._forward_3stream(obs, keys, actions, u_t, time,
                                         prefix_embs, prefix_pad, prefix_att,
                                         suffix_embs, suffix_pad, suffix_att, cond, view_cond)

        pad = torch.cat([prefix_pad, suffix_pad], dim=1)
        att = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad, att)
        prefix_pos, next_pos = self._prefix_positions(obs, keys)
        pos = torch.cat([prefix_pos, self._pos3d_after(next_pos, suffix_pad)], dim=2)
        out, _ = self.qwen.forward(
            attention_mask=self._mask4d(att_2d), 
            position_ids=pos,
            inputs_embeds=[prefix_embs, suffix_embs], 
            adarms_cond=[None, cond],
            stream_pad_masks=[prefix_pad, None, suffix_pad],
        )
        suffix_out = out[2][:, -self.config.action_horizon:].to(torch.float32)
        v_t = self.action_out_proj(suffix_out)
        loss = F.mse_loss(v_t, u_t, reduction="none")
        return {"loss_action": self._reduce_action_loss(loss, obs.action_pad_mask), "loss_view": None}

    def _view_valid_and_roles(self, obs, keys, B, num_cams, device, p_merged=None):
        """Per-camera validity (broadcast over frames+patches) and role ids for the view stream."""
        cam_masks = torch.stack([obs.image_masks[k].to(torch.bool) for k in keys], dim=1)  # (B,Ncam)
        if p_merged is None:
            p_merged = self._merged_per_frame(obs.image_grid_thw[keys[0]])
        view_valid = cam_masks[:, None, :, None].expand(
            B, self._num_view_frames, num_cams, p_merged
        ).reshape(B, -1)
        cam_role_ids = torch.stack([obs.image_roles[k].to(device=device, dtype=torch.long) for k in keys], dim=1)
        return view_valid, cam_role_ids

    def _flatten_view_cond(self, view_cond):
        """(B, Ncam, P, D) -> (B, Fc*Ncam*P, D): broadcast the current-frame cond over
        the future-frame axis, matching the _extract_view_gt flattening order."""
        B, Nc, P, D = view_cond.shape
        Fc = self._num_view_frames
        return view_cond.unsqueeze(1).expand(B, Fc, Nc, P, D).reshape(B, Fc * Nc * P, D)

    def _forward_3stream(self, obs, keys, actions, u_t, time,
                         prefix_embs, prefix_pad, prefix_att,
                         suffix_embs, suffix_pad, suffix_att, cond, view_cond):
        B = actions.shape[0]
        device = actions.device
        num_cams = len(keys)
        clean_view = self._extract_view_gt(obs, keys)  # (B, S_v, D)

        sigma_v = self.sample_view_sigma(B, device, action_time=time)
        eps_v = torch.randn_like(clean_view)
        sig_b = sigma_v.view(-1, 1, 1)
        noisy_view = sig_b * eps_v + (1.0 - sig_b) * clean_view

        view_valid, cam_role_ids = self._view_valid_and_roles(obs, keys, B, num_cams, device)
        view_cond_flat = self._flatten_view_cond(view_cond)
        view_embs, view_pad, view_att, cond_v = self.embed_view(
            noisy_view, num_cams, sigma_v, view_valid, cam_role_ids,
            view_cond=view_cond if self._use_frame_cond else None,
        )

        # Physical order [prefix | view | action]: the view stream
        # opens its own attention block (sees prefix + itself, blind to actions), the
        # action stream sees prefix + view + itself.
        pad = torch.cat([prefix_pad, view_pad, suffix_pad], dim=1)
        att = torch.cat([prefix_att, view_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad, att)
        prefix_pos, next_pos = self._prefix_positions(obs, keys)
        vs_pad = torch.cat([view_pad, suffix_pad], dim=1)
        pos = torch.cat([prefix_pos, self._pos3d_after(next_pos, vs_pad)], dim=2)
        out, _ = self.qwen.forward(
            attention_mask=self._mask4d(att_2d), 
            position_ids=pos,
            inputs_embeds=[prefix_embs, view_embs, suffix_embs],
            adarms_cond=[None, cond_v, cond], 
            view_norm_q=self.view_norm_q, 
            view_norm_k=self.view_norm_k,
            stream_pad_masks=[prefix_pad, view_pad, suffix_pad],
        )
        suffix_out = out[2][:, -self.config.action_horizon:].to(torch.float32)
        v_t = self.action_out_proj(suffix_out)
        loss_action = self._reduce_action_loss(
            F.mse_loss(v_t, u_t, reduction="none"), obs.action_pad_mask
        )
        loss_view = self._view_loss(out[1], cond_v, clean_view, noisy_view, eps_v, sigma_v, obs, keys)
        return {
            "loss_action": loss_action,
            "loss_view": loss_view,
            "view_copy_baseline": self._view_copy_baseline(clean_view, view_cond_flat, sigma_v, obs, keys),
        }

    def _view_loss(self, view_out, cond_v, clean_view, noisy_view, eps_v, sigma_v, obs, keys):
        """JiT x-param + v-loss reweighting (shared by the flow / fast / flow_fast models).

        The implied velocity error of an x-prediction is exactly
        ``(clean - x_pred) / sigma`` (v-loss fix, a8a71d3) — matching the sampler's
        ``v = (f_t - x_pred) / sigma`` conversion. ``noisy_view``/``eps_v`` are kept in
        the signature for call-site stability but no longer enter the loss.
        """
        B = clean_view.shape[0]
        del noisy_view, eps_v
        view_out = view_out.to(torch.float32)
        x_pred = self.view_out_proj(view_out, cond_v.to(torch.float32))
        sig = sigma_v.clamp_min(5e-2).view(B, 1, 1).to(torch.float32)
        diff = (clean_view.float() - x_pred) / sig
        return self._masked_view_mean(diff * diff, obs, keys)

    def _masked_view_mean(self, sq, obs, keys):
        B = sq.shape[0]
        N = sq.shape[1] // (self._num_view_frames * len(keys))  # merged tokens per frame
        if obs.future_image_masks is not None:
            fm = torch.stack([obs.future_image_masks[k].float() for k in keys], dim=2)  # (B,F,Ncam)
            if fm.shape[1] != self._num_view_frames:
                # _predict_single_future: GT collapsed to the furthest future frame, so the
                # per-frame validity must collapse the same way.
                fm = fm[:, -self._num_view_frames:]
            fm = fm.unsqueeze(-1).expand(-1, -1, -1, N).reshape(B, -1).unsqueeze(-1)
            return (sq * fm).sum() / (fm.sum().clamp_min(1.0) * sq.shape[-1])
        return sq.mean()

    @torch.no_grad()
    def _view_copy_baseline(self, clean_view, view_cond_flat, sigma_v, obs, keys):
        """Loss of a pure copy-the-current-frame predictor, in loss_view units.

        loss_view ~= this baseline means the expert is only copying its conditioning;
        only the margin BELOW it is real future prediction"""
        B = clean_view.shape[0]
        sig = sigma_v.clamp_min(5e-2).view(B, 1, 1).to(torch.float32)
        diff = (clean_view.float() - view_cond_flat) / sig
        return self._masked_view_mean(diff * diff, obs, keys)

    @torch.no_grad()
    def _extract_view_gt(self, obs, keys):
        """Encode the future frames into the flow-matching GT latents.

        Uses the EMA teacher when the wrapper has set one. With MEM, each camera's
        futures are encoded in ONE pass so the causal temporal attention runs over them;
        ``mem_video_target_frame_index=-1`` then collapses the GT to the furthest future
        frame only (``_predict_single_future``).
        """
        vision_model = self.vision_ema
        target_frame = self._mem_target_frame_index if self._use_mem_video_encoder else None
        batched = self._stack_cameras(obs.future_pixel_values, obs.future_image_grid_thw, keys)
        if batched is not None:
            out = self._encode_camera(*batched, vision_model=vision_model, target_frame_index=target_frame)[0]
            per_cam = list(out.chunk(len(keys), dim=0))  # Ncam x (B, F_eff, P, D)
        else:
            per_cam = [
                self._encode_camera(
                    obs.future_pixel_values[k], obs.future_image_grid_thw[k],   # (B, F, P_raw, pd), (B, F, 3)
                    vision_model=vision_model, target_frame_index=target_frame,
                )[0]
                for k in keys
            ]                                           # (B, F_eff, P, D)
        feats = torch.stack(per_cam, dim=2)             # (B, F_eff, Ncam, P, D)
        B, Fe, Nc, P, D = feats.shape
        # view math runs in float32
        return self._norm_view_latents(feats.view(B, Fe * Nc * P, D).detach().float())

    def _norm_view_latents(self, x):
        """Optional per-token, parameter-free LayerNorm of view-space latents.
        """
        if self._view_target_norm == "none":
            return x
        return F.layer_norm(x, x.shape[-1:])

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample_actions(self, device, obs, noise=None, num_steps=10, layout=None):
        """Flow sampling. ``layout`` (``prefix_layout`` of the CPU batch) enables the
        sync-free / CUDA-graph serving path; without it this is the original eager code."""
        if self._use_vision_expert:
            a, _ = self._sample_joint(device, obs, noise=noise, num_steps=num_steps, layout=layout)
            return a
        return self._sample_action_only(device, obs, noise=noise, num_steps=num_steps, layout=layout)

    # ------------------------------------------------------------------ #
    # Serving fast path: host-side layout, CUDA-graphed prefix, sync-free loop
    # ------------------------------------------------------------------ #
    def _prepare_layout_obs(self, obs):
        """Hook: (obs to derive the layout from, strip_fast_span flag)."""
        return obs, False

    def prefix_layout(self, obs) -> PrefixLayout:
        """:class:`PrefixLayout` of a CPU batch (call BEFORE moving it to the device),
        cached per distinct prompt content. Raises the same errors the device pass would."""
        if obs.input_ids.device.type != "cpu":
            raise ValueError("prefix_layout expects the CPU batch (before _obs_to_device)")
        keys = self._ordered_keys(obs)

        def _b(t):
            return t.detach().contiguous().numpy().tobytes()

        key = (
            _b(obs.input_ids), _b(obs.attention_mask),
            tuple((k, _b(obs.image_grid_thw[k]), _b(obs.image_masks[k]), _b(obs.image_roles[k])) for k in keys),
            None if obs.token_loss_mask is None else _b(obs.token_loss_mask),
        )
        hit = self._layout_cache.get(key)
        if hit is None:
            hit = self._build_layout(obs, keys)
            if len(self._layout_cache) >= 256:
                self._layout_cache.pop(next(iter(self._layout_cache)))
            self._layout_cache[key] = hit
        return hit

    def _build_layout(self, obs, keys) -> PrefixLayout:
        obs, strip = self._prepare_layout_obs(obs)
        B, L = obs.input_ids.shape
        ms = self.qwen.spatial_merge
        grid_key: dict[str, tuple] = {}
        img_counts: list[int] = []
        merged = None
        for k in keys:
            g = obs.image_grid_thw[k].reshape(-1, 3)
            if not bool((g == g[0]).all()):
                raise ValueError(f"mixed image grids in one batch: {g.unique(dim=0).tolist()}")
            rows = int(g.shape[0])
            t, h, w = (int(v) for v in g[0].tolist())
            grid_key[k] = (rows, t, h, w)
            per_frame = t * (h // ms) * (w // ms)
            merged = per_frame if merged is None else merged
            T = int(obs.pixel_values[k].shape[1])
            x = 1 if (self._use_mem_video_encoder and self._mem_target_frame_index is not None) else T
            img_counts.append(x * per_frame)
        is_img = obs.input_ids == self.qwen.image_token_id
        per_row = is_img.sum(dim=1)
        if not bool((per_row == sum(img_counts)).all()):
            raise ValueError(
                f"prompt carries {per_row.tolist()} image placeholder tokens but the "
                f"cameras produce {sum(img_counts)}; transform/model frame counts disagree."
            )
        if self._state_input == "continuous":
            if self._state_token_id is None:
                raise ValueError("state_input='continuous' requires state_token_id")
            n_state = (obs.input_ids == self._state_token_id).sum(dim=1)
            if not bool((n_state == 1).all()):
                raise ValueError(
                    f"state_input='continuous' expects exactly 1 state placeholder per "
                    f"prompt, found {n_state.tolist()} — transform/model disagree."
                )
        img_pos = is_img[0].nonzero(as_tuple=True)[0]
        cam_all_valid = {k: bool(obs.image_masks[k].to(torch.bool).all()) for k in keys}
        prefix_pos, next_pos = self._prefix_positions(obs, keys)  # CPU get_rope_index
        struct_key = (
            B, L, tuple(keys), tuple(grid_key[k] for k in keys), tuple(img_pos.tolist()),
            tuple(cam_all_valid[k] for k in keys), merged, strip,
        )
        return PrefixLayout(
            keys=keys, grid_key=grid_key, merged_per_frame=int(merged), img_counts=img_counts,
            cam_all_valid=cam_all_valid, img_pos=img_pos.contiguous(),
            prefix_pos=prefix_pos.contiguous(), next_pos=next_pos.contiguous(),
            struct_key=struct_key, strip_fast_span=strip,
        )

    def _flow_schedule(self, num_steps: int, device):
        """The sampler's float32 time grid ``tau_0 = 1, tau_{i+1} = tau_i + dt`` (stop when
        ``tau < -dt/2``), computed on the host with the same IEEE float32 additions the
        on-device loop used, so the values are bit-identical and the step count is known
        without a device->host sync. Returns ``(taus (n,), dt ())`` on ``device``, cached."""
        key = (int(num_steps), str(device))
        hit = self._schedule_cache.get(key)
        if hit is None:
            dt = np.float32(-1.0 / num_steps)
            tau, taus = np.float32(1.0), []
            while tau >= -dt / np.float32(2):
                taus.append(tau)
                tau = np.float32(tau + dt)
            taus_t = torch.tensor(np.asarray(taus, dtype=np.float32)).to(device)
            dt_t = torch.full((), float(dt), dtype=torch.float32, device=device)
            hit = self._schedule_cache[key] = (taus_t, dt_t)
        return hit

    def _prefix_stage(self, obs, keys, prefix_pos, next_pos, img_pos, layout, return_view_cond):
        """Everything computed once per inference before the denoise loop: prefix
        embeddings (ViT/MEM + placeholders + state), masks, positions and the prefix
        K/V cache. Pure device work when a layout is given (graph-capturable)."""
        if return_view_cond:
            prefix_embs, prefix_pad, prefix_att, view_cond = self.embed_prefix(
                obs, keys, return_view_cond=True, layout=layout, img_pos=img_pos
            )
        else:
            view_cond = None
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
                obs, keys, layout=layout, img_pos=img_pos
            )
        prefix_att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        if prefix_pos is None:
            prefix_pos, next_pos = self._prefix_positions(obs, keys, layout=layout)
        _, cache = self.qwen.forward(
            attention_mask=self._mask4d(prefix_att_2d), position_ids=prefix_pos,
            inputs_embeds=[prefix_embs, None, None], use_cache=True,
            stream_pad_masks=[prefix_pad, None, None],
        )
        return prefix_embs, prefix_pad, prefix_att, view_cond, cache, prefix_pos, next_pos

    def _run_prefix_stage(self, obs, keys, layout, return_view_cond):
        """``_prefix_stage`` — replayed from a CUDA graph on the serving path."""
        device = obs.state.device
        graph_ok = (
            layout is not None and self._prefix_graph is not None and not self.training
            and device.type == "cuda" and not torch.is_grad_enabled()
        )
        if not graph_ok:
            if layout is None:
                return self._prefix_stage(obs, keys, None, None, None, None, return_view_cond)
            d = layout.on(device)
            return self._prefix_stage(
                obs, keys, d["prefix_pos"], d["next_pos"], d["img_pos"], layout, return_view_cond
            )
        d = layout.on(device)
        tensors = {
            "pixel_values": {k: obs.pixel_values[k] for k in keys},
            "image_grid_thw": {k: obs.image_grid_thw[k] for k in keys},
            "image_masks": {k: obs.image_masks[k] for k in keys},
            "image_roles": {k: obs.image_roles[k] for k in keys},
            "input_ids": obs.input_ids, "attention_mask": obs.attention_mask, "state": obs.state,
            "prefix_pos": d["prefix_pos"], "next_pos": d["next_pos"], "img_pos": d["img_pos"],
        }
        key = (layout.struct_key, bool(return_view_cond), tensor_signature(tensors))

        def fn(t):
            o = dataclasses.replace(
                obs, pixel_values=t["pixel_values"], image_grid_thw=t["image_grid_thw"],
                image_masks=t["image_masks"], image_roles=t["image_roles"],
                input_ids=t["input_ids"], attention_mask=t["attention_mask"], state=t["state"],
            )
            return self._prefix_stage(
                o, keys, t["prefix_pos"], t["next_pos"], t["img_pos"], layout, return_view_cond
            )

        return self._prefix_graph(key, fn, (tensors,))

    def _step_graph_ok(self, ref: torch.Tensor) -> bool:
        return (
            self._step_graph is not None and not self.training and not torch.is_grad_enabled()
            and ref.device.type == "cuda"
        )

    def _run_denoise_joint(self, prefix_pad, prefix_att, next_pos, cache, a_t, f_t, tau,
                           num_cams, view_valid, cam_role_ids, view_cond):
        """One joint denoise step — the eager step replayed from a CUDA graph under
        ``compile_mode="graph"``, otherwise ``_denoise_joint`` itself (compiled or eager)."""
        if not self._step_graph_ok(a_t):
            return self._denoise_joint(
                prefix_pad, prefix_att, next_pos, cache, a_t, f_t, tau,
                num_cams, view_valid, cam_role_ids, view_cond,
            )
        # The (k, v) prefix tensors are graph inputs; the DeltaNet cache objects in the
        # same list are unused by the expert streams and stay constants of the capture.
        kv = [c for c in cache if isinstance(c, tuple)]
        consts = [None if isinstance(c, tuple) else c for c in cache]
        tensors = {
            "prefix_pad": prefix_pad, "prefix_att": prefix_att, "next_pos": next_pos, "kv": kv,
            "a_t": a_t, "f_t": f_t, "tau": tau, "view_valid": view_valid,
            "cam_role_ids": cam_role_ids, "view_cond": view_cond,
        }
        key = ("joint", int(num_cams), tensor_signature(tensors))

        def fn(t):
            it = iter(t["kv"])
            full = [next(it) if c is None else c for c in consts]
            return self._denoise_joint(
                t["prefix_pad"], t["prefix_att"], t["next_pos"], full, t["a_t"], t["f_t"],
                t["tau"], num_cams, t["view_valid"], t["cam_role_ids"], t["view_cond"],
            )

        return self._step_graph(key, fn, (tensors,))

    def _run_denoise_action(self, prefix_pad, next_pos, cache, x_t, t):
        """Action-only twin of :meth:`_run_denoise_joint`."""
        if not self._step_graph_ok(x_t):
            return self._denoise_action(prefix_pad, next_pos, cache, x_t, t)
        kv = [c for c in cache if isinstance(c, tuple)]
        consts = [None if isinstance(c, tuple) else c for c in cache]
        tensors = {"prefix_pad": prefix_pad, "next_pos": next_pos, "kv": kv, "x_t": x_t, "t": t}
        key = ("action", tensor_signature(tensors))

        def fn(tt):
            it = iter(tt["kv"])
            full = [next(it) if c is None else c for c in consts]
            return self._denoise_action(tt["prefix_pad"], tt["next_pos"], full, tt["x_t"], tt["t"])

        return self._step_graph(key, fn, (tensors,))

    @torch.no_grad()
    def _sample_action_only(self, device, obs, noise=None, num_steps=10, layout=None):
        B = obs.state.shape[0]
        keys = layout.keys if layout is not None else self._ordered_keys(obs)
        if noise is None:
            noise = self.sample_noise((B, self.config.action_horizon, self.config.action_dim), device)
        _, prefix_pad, _, _, cache, _, next_pos = self._run_prefix_stage(obs, keys, layout, False)
        taus, dt = self._flow_schedule(num_steps, device)
        x_t = noise
        for i in range(taus.shape[0]):
            t = taus[i]
            v = self._run_denoise_action(prefix_pad, next_pos, cache, x_t, t.expand(B))
            x_t = x_t + dt * v
        return x_t

    def _denoise_action(self, prefix_pad, next_pos, cache, x_t, timestep):
        suffix_embs, suffix_pad, suffix_att, cond = self.embed_suffix(x_t, timestep)
        B = prefix_pad.shape[0]
        Sp, Ss = prefix_pad.shape[1], suffix_pad.shape[1]
        prefix_pad_2d = prefix_pad[:, None, :].expand(B, Ss, Sp)
        suffix_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full = torch.cat([prefix_pad_2d, suffix_2d], dim=2)
        pos = self._pos3d_after(next_pos, suffix_pad)
        out, _ = self.qwen.forward(
            attention_mask=self._mask4d(full), position_ids=pos,
            past_key_values=cache, inputs_embeds=[None, suffix_embs], adarms_cond=[None, cond],
            stream_pad_masks=[None, None, suffix_pad],
        )
        suffix_out = out[2][:, -self.config.action_horizon:].to(torch.float32)
        return self.action_out_proj(suffix_out)

    @torch.no_grad()
    def _sample_joint(self, device, obs, noise=None, num_steps=10, layout=None):
        B = obs.state.shape[0]
        keys = layout.keys if layout is not None else self._ordered_keys(obs)
        num_cams = len(keys)
        _, prefix_pad, prefix_att, view_cond, cache, _, next_pos = self._run_prefix_stage(
            obs, keys, layout, self._use_frame_cond
        )
        if noise is None:
            noise = self.sample_noise((B, self.config.action_horizon, self.config.action_dim), device)
        a_t = noise
        p_merged = (
            layout.merged_per_frame if layout is not None
            else self._merged_per_frame(obs.image_grid_thw[keys[0]])
        )
        S_v = self._num_view_frames * num_cams * p_merged
        f_t = self.sample_noise((B, S_v, self._view_gt_dim), device)
        view_valid, cam_role_ids = self._view_valid_and_roles(
            obs, keys, B, num_cams, device, p_merged=p_merged
        )

        taus, dt = self._flow_schedule(num_steps, device)
        for i in range(taus.shape[0]):
            tau = taus[i]
            v_a, x_v = self._run_denoise_joint(
                prefix_pad, prefix_att, next_pos, cache, a_t, f_t, tau.expand(B),
                num_cams, view_valid, cam_role_ids,
                view_cond if self._use_frame_cond else None,
            )
            a_t = a_t + dt * v_a
            # tau IS the view noise level (f_t starts as pure noise at tau=1 and
            # embed_view is conditioned on tau as sigma), so the x-pred -> velocity
            # conversion divides by tau, mirroring the training-side sig_clamped.
            sig = tau.clamp_min(5e-2)
            f_t = f_t + dt * ((f_t - x_v) / sig)
        return a_t, f_t

    def _denoise_joint(self, prefix_pad, prefix_att, next_pos, cache, a_t, f_t, tau, num_cams, view_valid, cam_role_ids, view_cond=None):
        suffix_embs, suffix_pad, suffix_att, cond = self.embed_suffix(a_t, tau)
        view_embs, view_pad, view_att, cond_v = self.embed_view(
            f_t, num_cams, tau, view_valid, cam_role_ids,
            view_cond=view_cond,
        )
        # Same physical order as training: [prefix | view | action].
        pad = torch.cat([prefix_pad, view_pad, suffix_pad], dim=1)
        att = torch.cat([prefix_att, view_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad, att)
        Sp = prefix_pad.shape[1]
        att_2d = att_2d[:, Sp:, :]
        pos = self._pos3d_after(next_pos, torch.cat([view_pad, suffix_pad], dim=1))
        out, _ = self.qwen.forward(
            attention_mask=self._mask4d(att_2d), position_ids=pos,
            past_key_values=cache, inputs_embeds=[None, view_embs, suffix_embs],
            adarms_cond=[None, cond_v, cond], view_norm_q=self.view_norm_q, view_norm_k=self.view_norm_k,
            stream_pad_masks=[None, view_pad, suffix_pad],
        )
        suffix_out = out[2][:, -self.config.action_horizon:].to(torch.float32)
        v_a = self.action_out_proj(suffix_out)
        x_v = self.view_out_proj(out[1].to(torch.float32), cond_v.to(torch.float32))
        return v_a, x_v
