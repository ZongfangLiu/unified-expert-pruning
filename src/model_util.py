import logging
from typing import Any, Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_NATIVE_TRANSFORMERS_MODELS = (
    "DeepSeek-V2-Lite-Chat",
    "ERNIE-4.5-21B-A3B-PT",
    "OLMoE-1B-7B-0125",
    "Qwen3-30B-A3B",
)


MODEL_ATTRS = {
    "Qwen3MoeForCausalLM": {
        "moe_block": "mlp",
        "gate_proj": "gate_proj",
        "up_proj": "up_proj",
        "down_proj": "down_proj",
        "experts": "experts",
        "fused": False,
        "router": "gate",
        "num_experts": "num_experts",
        "num_experts_per_tok": "num_experts_per_tok",
    },
    "DeepseekV2ForCausalLM": {
        "moe_block": "mlp",
        "gate_proj": "gate_proj",
        "up_proj": "up_proj",
        "down_proj": "down_proj",
        "experts": "experts",
        "fused": False,
        "router": "gate",
        "num_experts": "n_routed_experts",
        "num_experts_per_tok": "num_experts_per_tok",
    },
    "Ernie4_5_MoEForCausalLM": {
        "moe_block": "mlp",
        "gate_proj": "gate_proj",
        "up_proj": "up_proj",
        "down_proj": "down_proj",
        "experts": "experts",
        "fused": False,
        "router": "gate",
        "num_experts": "moe_num_experts",
        "num_experts_per_tok": "num_experts_per_tok",
    },
    "Ernie4_5_MoeForCausalLM": {
        "moe_block": "mlp",
        "gate_proj": "gate_proj",
        "up_proj": "up_proj",
        "down_proj": "down_proj",
        "experts": "experts",
        "fused": False,
        "router": "gate",
        "num_experts": "moe_num_experts",
        "num_experts_per_tok": "moe_k",
    },
    "OlmoeForCausalLM": {
        "moe_block": "mlp",
        "gate_proj": "gate_proj",
        "up_proj": "up_proj",
        "down_proj": "down_proj",
        "experts": "experts",
        "fused": False,
        "router": "gate",
        "num_experts": "num_experts",
        "num_experts_per_tok": "num_experts_per_tok",
    },
}

def _tensor_ndim(value: Any) -> int | None:
    if isinstance(value, nn.Parameter):
        value = value.data
    if torch.is_tensor(value):
        return value.ndim
    return None


def _looks_like_fused_experts(experts: Any) -> bool:
    if experts is None:
        return False
    gate_up_proj = getattr(experts, "gate_up_proj", None)
    down_proj = getattr(experts, "down_proj", None)
    if gate_up_proj is None or down_proj is None:
        return False
    gate_dim = _tensor_ndim(gate_up_proj)
    down_dim = _tensor_ndim(down_proj)
    if gate_dim is None or down_dim is None:
        return False
    return gate_dim >= 3 and down_dim >= 3


def resolve_model_attrs(model: nn.Module, moe: nn.Module | None = None) -> dict[str, Any]:
    base = MODEL_ATTRS[model.__class__.__name__]
    if base.get("fused", False):
        return base
    if moe is None:
        try:
            moe = get_moe(model, 0)
        except Exception:
            moe = None
    experts = None
    if moe is not None:
        try:
            experts = getattr(moe, base["experts"])
        except Exception:
            experts = None
    if not _looks_like_fused_experts(experts):
        return base
    updated = dict(base)
    updated["fused"] = True
    if getattr(experts, "gate_up_proj", None) is not None:
        updated["gate_proj"] = "gate_up_proj"
        updated["up_proj"] = "gate_up_proj"
    if getattr(experts, "down_proj", None) is not None:
        updated["down_proj"] = "down_proj"
    if hasattr(model, "config") and hasattr(model.config, "num_local_experts"):
        updated["num_experts"] = "num_local_experts"
    return updated


def maybe_resolve_model_attrs(
    model: nn.Module, moe: nn.Module | None = None
) -> dict[str, Any] | None:
    if model.__class__.__name__ not in MODEL_ATTRS:
        return None
    return resolve_model_attrs(model, moe)


def _iter_moe_attr_candidates(
    model_name: str, configured_attr: str | Sequence[str]
) -> list[str]:
    candidates: list[str] = []

    def _add(attr_name: str | None) -> None:
        if attr_name and attr_name not in candidates:
            candidates.append(attr_name)

    if isinstance(configured_attr, str):
        _add(configured_attr)
    else:
        for attr_name in configured_attr:
            _add(attr_name)

    return candidates


def _looks_like_moe_block(
    module: nn.Module, experts_attr: str | None, router_attr: str | None
) -> bool:
    if experts_attr is None or not hasattr(module, experts_attr):
        return False
    if router_attr is None:
        return True
    return hasattr(module, router_attr)


def get_moe(model, layer):
    model_name = model.__class__.__name__
    if model_name not in MODEL_ATTRS:
        raise KeyError(f"Unsupported model class for MoE lookup: {model_name}")

    model_attrs = MODEL_ATTRS[model_name]
    layer_module = model.model.layers[layer]
    candidates = _iter_moe_attr_candidates(model_name, model_attrs["moe_block"])
    for moe_attr_name in candidates:
        if hasattr(layer_module, moe_attr_name):
            return getattr(layer_module, moe_attr_name)

    experts_attr = model_attrs.get("experts")
    router_attr = model_attrs.get("router")
    for child_name, child in layer_module.named_children():
        if _looks_like_moe_block(child, experts_attr, router_attr):
            logger.info(
                "Resolved MoE block for %s layer %s via structural fallback: %s",
                model_name,
                layer,
                child_name,
            )
            return child

    available = [name for name, _ in layer_module.named_children()]
    raise AttributeError(
        f"{layer_module.__class__.__name__} at layer {layer} has no MoE block matching "
        f"{candidates}. Available child modules: {available or ['<none>']}."
    )


def patched_model_map(model: str):
    return model


def register_vllm_transformers_compat() -> None:
    """Patch small Transformers 5 tokenizer API gaps expected by vLLM 0.10."""
    try:
        from transformers.tokenization_utils_tokenizers import TokenizersBackend
    except Exception as exc:
        logger.debug("Skipping vLLM tokenizer compatibility patch: %s", exc)
        return

    if hasattr(TokenizersBackend, "all_special_tokens_extended"):
        return

    def all_special_tokens_extended(self):
        return self.all_special_tokens

    TokenizersBackend.all_special_tokens_extended = property(  # type: ignore[attr-defined]
        all_special_tokens_extended
    )
    logger.info(
        "Patched Transformers TokenizersBackend.all_special_tokens_extended "
        "for vLLM compatibility."
    )


def should_trust_remote_code(model_name_or_path: str) -> bool:
    model_name_or_path = str(model_name_or_path)
    return not any(
        native_model_name in model_name_or_path
        for native_model_name in _NATIVE_TRANSFORMERS_MODELS
    )
