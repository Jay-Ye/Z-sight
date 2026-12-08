"""Z-sight model: a Mixture-of-Transformers VLA on a Qwen VLM backbone.

The prefix expert is a full Qwen VLM (native Qwen ViT + Qwen LLM). The flow-matching
action expert and the foresight (vision) expert are Qwen-style decoder stacks that share
Qwen's head geometry so they join the prefix's concatenated attention per layer.

See ``register.py`` (registers ``@register_baseline("z_sight")``).
"""
