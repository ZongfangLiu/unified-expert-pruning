from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Optional
import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
import re
from dataclasses import dataclass
import logging
import pathlib

from metrics import OnlineStatsTracker
from scoring import observer_metric_for_method

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseTransformerObserverHookConfig:
    state_attr_name: str = "hook_state"
    hook_attr_name: str = "hooks"
    module_name_to_hook_regex: Optional[str] = None
    module_class_name_to_hook_regex: Optional[nn.Module] = None


class BaseTransformerObserver(ABC):
    def __init__(
        self,
        model,
        hook_config: Optional[BaseTransformerObserverHookConfig] = None,
    ):
        self.model = model
        self.hook_config = hook_config
        self.hooks = []
        self.state: dict[Any, Any] = {}
        self._hook_model()
        logger.info(
            "%s initialized for %s.",
            self.__class__.__name__,
            self.model.__class__.__name__,
        )

    @abstractmethod
    def _hook_factory(self, module: nn.Module, layer_number: int) -> callable:
        """
        Factory method to create a hook function for the given module.
        This method should be implemented by subclasses to define how the
        hook function should behave.
        """
        raise NotImplementedError("Subclasses must implement _hook_factory method.")

    def report_state(self) -> dict[str, Any]:
        """
        Method to report the current state of the observer. Can be overridden to inject
        custom behaviours.
        """
        return self.state

    def close_hooks(self):
        """Close all hooks registered to the model."""
        self.reset()  # Reset the state before closing hooks
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        logger.debug("All hooks closed for %s.", self.model.__class__.__name__)

    def reset(self):
        """Reset the observer state."""
        del self.state
        gc.collect()
        self.state = {}
        logger.debug("Observer state reset for %s.", self.model.__class__.__name__)

    def save_state(self, file_path: str | pathlib.Path):
        self._move_state_tensors_to_cpu()
        if isinstance(file_path, str):
            file_path = pathlib.Path(file_path)
        if not file_path.parent.exists():
            file_path.parent.mkdir(parents=True, exist_ok=True)
        state_dict = self.report_state()
        with open(file_path, "wb") as f:
            torch.save(state_dict, f)
        logger.info("State saved to %s", file_path)

    def _move_state_tensors_to_cpu(self):
        """
        Move all tensors in the state dictionary to CPU.
        This is useful before saving the state to avoid GPU memory issues.
        """
        for layer_number, layer_state in self.state.items():
            for key, value in layer_state.items():
                if isinstance(value, torch.Tensor):
                    self.state[layer_number][key] = value.cpu()
                elif isinstance(value, OnlineStatsTracker):
                    value.count = value.count.cpu()
                    value.mean = value.mean.cpu()
                    value.mean_compensation = value.mean_compensation.cpu()
                    value.device = torch.device("cpu")
    def _validate_hook_config(self):
        if self.hook_config is None:
            return
        if (
            self.hook_config.module_name_to_hook_regex is None
            and self.hook_config.module_class_name_to_hook_regex is None
        ):
            raise ValueError(
                "At least one of 'module_n`ame_to_hook_regex' or "
                "'module_type_to_hook_regex' must be provided in the hook config."
            )
        if (
            self.hook_config.module_name_to_hook_regex is not None
            and self.hook_config.module_class_name_to_hook_regex is not None
        ):
            logger.warning(
                "Both 'module_name_to_hook_regex' and 'module_type_to_hook_regex' are "
                "provided. Both conditions must be satisfied to hook the module."
            )

    def _hook_model(self):
        for name, module in self.model.named_modules():
            hook_module = False
            if (
                self.hook_config.module_name_to_hook_regex
                and re.search(self.hook_config.module_name_to_hook_regex, name)
            ) or (
                self.hook_config.module_class_name_to_hook_regex
                and re.search(
                    self.hook_config.module_class_name_to_hook_regex,
                    module.__class__.__name__,
                )
            ):
                hook_module = True
            if hook_module:
                layer_number = int(re.search(r"\d+", name).group(0))
                hook_fn = self._hook_factory(module, layer_number)
                hook = module.register_forward_hook(hook_fn)
                self.hooks.append(hook)
                logger.info("Hooked module: %s at layer %d", name, layer_number)
        if len(self.hooks) == 0:
            raise ValueError(
                "No modules matched the provided hook configuration. "
                "Check your hook configuration settings."
            )

    @classmethod
    def _get_registry_for_cls(cls) -> dict[str, type[BaseTransformerObserver]]:
        """Helper to get the registry from the specific class 'cls'."""
        if not hasattr(cls, "_architecture_registry") or not isinstance(
            cls._architecture_registry, dict
        ):
            raise AttributeError(
                f"Class {cls.__name__} must define its own "
                "`_architecture_registry: dict[str, type] = {{}}` "
                f"to use the common registration/creation methods."
            )
        return cls._architecture_registry

    @classmethod
    def register_implementation(cls, *arch_names: str):
        """
        Class method decorator to register a concrete observer implementation.
        'cls' is the class on which this decorator's factory is called and
        'sub_cls' is the class being decorated.
        """

        def decorator(sub_cls: type[BaseTransformerObserver]):
            registry = cls._get_registry_for_cls()

            for name in arch_names:
                if name in registry:
                    raise RuntimeError(
                        f"Architecture {name} already registered with "
                        f"{registry[name].__name__} for {cls.__name__}."
                    )
                registry[name] = sub_cls
            return sub_cls

        return decorator

    @classmethod
    def create_from_registry(
        cls,
        model: nn.Module,
        hook_config: Optional[BaseTransformerObserverHookConfig] = None,
        return_rank_0_only: bool = True,
        **kwargs: Any,
    ) -> BaseTransformerObserver:
        registry = cls._get_registry_for_cls()
        model_cls_name = model.__class__.__name__

        specific_observer_cls = registry.get(model_cls_name)

        if specific_observer_cls:
            return specific_observer_cls(
                model,
                hook_config=hook_config,
                return_rank_0_only=return_rank_0_only,
                **kwargs,
            )
        else:
            raise ValueError(
                "Unsupported architecture for "
                f"{cls.__name__}: {model_cls_name}. "
                "Registered architectures in "
                f"{cls.__name__}._architecture_registry: "
                f"{list(registry.keys())}"
            )


# --- MoE Transformer Observer ---------------------------------------------------------


@dataclass
class MoETransformerObserverConfig(BaseTransformerObserverHookConfig):
    num_experts_attr_name: str = "num_experts"
    top_k_attr_name: str = "top_k"
    fused_experts: bool = False
    pruning_metrics_to_record: Optional[list[str]] = None
    unified_alpha: float = 0.0
    unified_beta: float = 2.0
    unified_b: int = 1
    unified_router_weight_source: str = "fixed"
    unified_renormalize_router_weights: bool = True


class MoETransformerObserver(BaseTransformerObserver):
    """Record fixed-path unified expert scores for MoE pruning."""

    _UNIFIED_SCORE_METRICS = {
        "unified_score",
    }
    _SUPPORTED_PRUNING_METRICS = {
        "expert_frequency",
        "unified_score",
    }

    @classmethod
    def _canonical_pruning_metric_name(cls, metric_name: str) -> str:
        metric = observer_metric_for_method(metric_name)
        if metric == "frequency":
            return "expert_frequency"
        return metric

    def _normalize_requested_pruning_metrics(self) -> set[str]:
        requested = self.hook_config.pruning_metrics_to_record or []
        if not requested:
            return {"unified_score"}
        normalized = {self._canonical_pruning_metric_name(metric) for metric in requested}
        unsupported = normalized - self._SUPPORTED_PRUNING_METRICS
        if unsupported:
            raise ValueError(
                "Unsupported pruning metrics for this release: "
                f"{sorted(unsupported)}. Supported metrics: "
                f"{sorted(self._SUPPORTED_PRUNING_METRICS)}."
            )
        return normalized

    def _should_record_pruning_metric(self, metric_name: str) -> bool:
        return metric_name in self._normalize_requested_pruning_metrics()

    def _uses_fixed_router_weights(self) -> bool:
        requested = self._normalize_requested_pruning_metrics()
        return bool(
            requested & self._UNIFIED_SCORE_METRICS
            and float(self.hook_config.unified_alpha) != 0.0
        )

    def _router_tensor_is_probability_distribution(
        self, layer_number: int, router_tensor: torch.Tensor
    ) -> bool:
        cache = getattr(self, "_router_probability_output_cache", None)
        if cache is None:
            cache = {}
            self._router_probability_output_cache = cache
        if layer_number in cache:
            return cache[layer_number]

        if not torch.is_floating_point(router_tensor) or router_tensor.ndim != 2:
            cache[layer_number] = False
            return False

        with torch.no_grad():
            scores = router_tensor.detach().float()
            is_prob = bool(
                torch.isfinite(scores).all().item()
                and (scores >= -1e-6).all().item()
                and torch.allclose(
                    scores.sum(dim=-1),
                    torch.ones(scores.shape[0], device=scores.device, dtype=scores.dtype),
                    rtol=1e-3,
                    atol=1e-3,
                )
            )

        cache[layer_number] = is_prob
        return is_prob

    def _renormalize_topk_router_weights(
        self,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor,
    ) -> torch.Tensor:
        if selected_experts is None:
            raise ValueError("Cannot renormalize router weights without selected experts.")
        topk_weights = torch.gather(routing_weights, 1, selected_experts)
        denom = topk_weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(routing_weights.dtype).eps
        )
        routing_weights = routing_weights / denom
        return torch.clamp(routing_weights, min=torch.finfo(routing_weights.dtype).eps)

    def _fixed_router_weights(
        self,
        router_logits: torch.Tensor,
        selected_experts: torch.Tensor,
        layer_number: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self._router_tensor_is_probability_distribution(layer_number, router_logits):
            routing_weights = router_logits.float().to(device)
        else:
            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float).to(device)

        if not self.hook_config.unified_renormalize_router_weights:
            return routing_weights
        return self._renormalize_topk_router_weights(routing_weights, selected_experts)

    def report_state(self) -> dict[str, Any]:
        reported_state = {}
        for layer_num, layer_state in self.state.items():
            layer_report = {}
            for k, v in layer_state.items():
                layer_report[k] = v.mean if isinstance(v, OnlineStatsTracker) else v
            reported_state[layer_num] = layer_report
        return reported_state

    def _initialize_state(self, output: torch.Tensor, num_experts: int):
        device = "cpu"
        layer_state = {}
        layer_state["total_tokens"] = torch.tensor(0, device=device, dtype=torch.long)
        layer_state["expert_frequency"] = torch.zeros(
            num_experts, device=device, dtype=torch.long
        )
        for metric_name in self._UNIFIED_SCORE_METRICS:
            if self._should_record_pruning_metric(metric_name):
                if int(self.hook_config.unified_b) == 1:
                    layer_state[metric_name] = OnlineStatsTracker(
                        shape=(num_experts,),
                        count_shape=(num_experts,),
                        device=device,
                        dtype=torch.float32,
                    )
                else:
                    layer_state[metric_name] = torch.zeros(
                        (num_experts,),
                        device=device,
                        dtype=torch.float64,
                        requires_grad=False,
                    )
        return layer_state

    def _hook_factory(self, module: nn.Module, layer_number: int) -> callable:
        record_unified_score = self._should_record_pruning_metric(
            "unified_score"
        )
        needs_fixed_router_weights = self._uses_fixed_router_weights()
        unified_alpha = float(self.hook_config.unified_alpha)
        unified_beta = float(self.hook_config.unified_beta)
        unified_b = int(self.hook_config.unified_b)

        def _get_nested_attr(root: object, dotted: str):
            cur = root
            for part in dotted.split("."):
                cur = getattr(cur, part)
            return cur

        def _get_attr_with_fallbacks(root: object, primary: str, fallbacks: list[str]):
            for path in [primary, *fallbacks]:
                try:
                    return _get_nested_attr(root, path)
                except AttributeError:
                    continue
            raise AttributeError(
                f"Could not resolve attribute '{primary}' (fallbacks={fallbacks}) on {root.__class__.__name__}."
            )

        num_experts = _get_attr_with_fallbacks(
            module,
            self.hook_config.num_experts_attr_name,
            ["num_experts", "gate.num_experts", "router.num_experts"],
        )
        top_k = _get_attr_with_fallbacks(
            module,
            self.hook_config.top_k_attr_name,
            ["top_k", "gate.top_k", "router.top_k"],
        )

        experts_module = getattr(module, "experts", None)
        if experts_module is not None and hasattr(experts_module, "num_experts"):
            try:
                maybe_num_experts = int(getattr(experts_module, "num_experts"))
                if maybe_num_experts > 0:
                    num_experts = maybe_num_experts
            except Exception:
                pass

        try:
            top_k = int(top_k)
            num_experts = int(num_experts)
        except Exception as e:
            raise ValueError(
                f"Invalid num_experts/top_k for {module.__class__.__name__} at layer {layer_number}: "
                f"num_experts={num_experts!r}, top_k={top_k!r}"
            ) from e

        if top_k > num_experts:
            top_k = num_experts
        if num_experts is None or top_k is None:
            raise ValueError(
                f"Module {module.__class__.__name__} at layer {layer_number} "
                "does not have expected 'num_experts' or 'top_k' attributes. Check "
                "HookConfig settings."
            )

        @torch.no_grad()
        def _hook_fn(module, args, output):
            input = args[0]  # (batch_size, seq_len, hidden_dim)
            device = input.device
            if layer_number not in self.state:
                self.state[layer_number] = self._initialize_state(output, num_experts)
            batch_size, sequence_length, hidden_dim = input.shape
            flat_input = input.view(-1, hidden_dim)  # total_seq_len, hidden
            activations = torch.zeros(
                (num_experts, *flat_input.shape), device=device, dtype=flat_input.dtype
            )

            router_logits = None
            selected_experts = None

            if self.hook_config.fused_experts:
                router_out = module.router(flat_input)  # (total_tokens, num_experts)
                if isinstance(router_out, (tuple, list)) and len(router_out) >= 1:
                    router_logits = router_out[0]
                else:
                    router_logits = router_out
                if not torch.is_tensor(router_logits) or router_logits.ndim != 2:
                    raise ValueError(
                        f"Unexpected router output for {module.__class__.__name__} at layer {layer_number}: "
                        f"type={type(router_out)}"
                    )
                if router_logits.shape == (num_experts, batch_size * sequence_length):
                    router_logits = router_logits.T
                _, selected_experts = torch.topk(router_logits, top_k, dim=-1)

                _, router_scores = output  # (num_experts, total_tokens)
                selected_experts = selected_experts.to(device)
                router_indices = (
                    torch.arange(batch_size * sequence_length, device=device)
                    .view(1, -1)
                    .expand(router_scores.size(0), -1)
                )
                router_indices = router_indices.reshape(-1, 1).expand(-1, hidden_dim)
                routed_in = torch.gather(
                    input=flat_input,
                    dim=0,
                    index=router_indices,
                ).to(device)
                routed_out = module.experts(routed_in)
                activations = routed_out.view(num_experts, *flat_input.shape)

            else:  # loop based MoE execution
                if isinstance(output, (tuple, list)) and len(output) > 0:
                    maybe_router_logits = output[-1]
                    if torch.is_tensor(maybe_router_logits) and maybe_router_logits.ndim == 2:
                        router_logits = maybe_router_logits

                if router_logits is None:
                    router_module = None
                    if hasattr(module, "router"):
                        router_module = getattr(module, "router")
                    elif hasattr(module, "gate"):
                        router_module = getattr(module, "gate")

                    if router_module is not None and callable(router_module):
                        router_out = router_module(flat_input)
                        if isinstance(router_out, (tuple, list)) and len(router_out) >= 1:
                            router_logits = router_out[0]
                        else:
                            router_logits = router_out

                if router_logits is None or not torch.is_tensor(router_logits):
                    raise ValueError(
                        f"Could not infer router logits for {module.__class__.__name__} at layer {layer_number}."
                    )
                if router_logits.shape == (num_experts, batch_size * sequence_length):
                    router_logits = router_logits.T
                _, selected_experts = torch.topk(router_logits, top_k, dim=-1)

                experts = getattr(module, "experts", None)
                if isinstance(experts, (nn.ModuleList, list, tuple)):
                    for idx, expert in enumerate(experts):
                        if idx >= num_experts:
                            break
                        activations[idx] = expert(flat_input).to(device)
                elif experts is not None and hasattr(experts, "gate_up_proj") and hasattr(
                    experts, "down_proj"
                ):
                    act_fn = getattr(experts, "act_fn", None)
                    if act_fn is None:
                        raise ValueError(
                            f"{experts.__class__.__name__} has no act_fn; cannot compute per-expert activations."
                        )
                    for idx in range(num_experts):
                        gate, up = F.linear(flat_input, experts.gate_up_proj[idx]).chunk(
                            2, dim=-1
                        )
                        hidden = act_fn(gate) * up
                        activations[idx] = F.linear(hidden, experts.down_proj[idx]).to(
                            device
                        )
                else:
                    raise ValueError(
                        f"Unsupported experts container for {module.__class__.__name__} at layer {layer_number}: "
                        f"type={type(experts)}"
                    )

            del flat_input
            num_tokens = batch_size * sequence_length
            num_tokens = torch.tensor(num_tokens, device="cpu", dtype=torch.long)

            expert_frequency = torch.bincount(
                selected_experts.view(-1), minlength=num_experts
            ).to(device)

            self.state[layer_number]["total_tokens"] += num_tokens
            self.state[layer_number]["expert_frequency"] += expert_frequency.to(
                "cpu", torch.long
            )

            unified_score = None
            if record_unified_score:
                unified_dtype = (
                    torch.float32
                    if int(self.hook_config.unified_b) == 1
                    else torch.float64
                )
                unified_score = torch.zeros(
                    num_experts, device=device, dtype=unified_dtype
                )
            fixed_routing_weights = None
            if needs_fixed_router_weights:
                fixed_routing_weights = self._fixed_router_weights(
                    router_logits,
                    selected_experts,
                    layer_number,
                    device,
                )

            for i in range(num_experts):
                active_mask = (selected_experts == i).any(dim=-1).to(device)
                if not active_mask.any():
                    continue
                active_fixed_router_weights = None
                if fixed_routing_weights is not None:
                    active_fixed_router_weights = fixed_routing_weights[active_mask, i]

                if unified_score is not None:
                    selected_activations = activations[i, active_mask, :].float()
                    activation_norm = selected_activations.norm(p=2, dim=-1)
                    unified_base_scores = activation_norm.pow(unified_beta).nan_to_num(
                        nan=0.0, posinf=0.0, neginf=0.0
                    )

                    def _assign_unified_score(
                        target: torch.Tensor | None,
                        metric_name: str,
                        router_weights: torch.Tensor | None,
                    ) -> None:
                        if target is None:
                            return
                        unified_scores = unified_base_scores
                        if unified_alpha != 0.0:
                            if router_weights is None:
                                raise ValueError(
                                    f"{metric_name} requires fixed router weights but none were available."
                                )
                            unified_scores = (
                                unified_scores
                                * router_weights.float().pow(unified_alpha)
                            ).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                        reduction = (
                            unified_scores.mean
                            if unified_b == 1
                            else unified_scores.sum
                        )
                        target[i] = reduction().to(
                            device=device,
                            dtype=target.dtype,
                        )

                    _assign_unified_score(
                        unified_score,
                        "unified_score",
                        active_fixed_router_weights,
                    )

            if unified_score is not None:
                if unified_b == 1:
                    self.state[layer_number]["unified_score"].update(
                        unified_score, expert_frequency
                    )
                else:
                    self.state[layer_number]["unified_score"] += (
                        unified_score.to(device="cpu")
                    )

            del (
                activations,
                selected_experts,
                router_logits,
                expert_frequency,
            )
            gc.collect()

        return _hook_fn


# --- Concrete Config Implementations ----


@dataclass
class Qwen3MoEObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "Qwen3MoeSparseMoeBlock"
    num_experts_attr_name: str = "gate.num_experts"
    top_k_attr_name: str = "gate.top_k"


@dataclass
class DeepSeekMoEObserverHookConfig(MoETransformerObserverConfig):
    # Support both the older patched class name (`DeepseekV2MoE`) and the
    # native transformers class name (`DeepseekV2Moe`).
    module_class_name_to_hook_regex: Optional[str] = r"DeepseekV2Mo[eE]"
    num_experts_attr_name: str = "experts.num_experts"
    top_k_attr_name: str = "top_k"
    fused_experts: bool = False


@dataclass
class Ernie4_5MoEObserverHookConfig(MoETransformerObserverConfig):
    # Hook the actual MoE block used by the HF implementation; older patched variants
    # used `Ernie4_5_MoeMLP`, but the in-tree model exposes experts on
    # `Ernie4_5_MoeSparseMoeBlock`.
    module_class_name_to_hook_regex: Optional[str] = "Ernie4_5_MoeSparseMoeBlock"
    num_experts_attr_name: str = "num_experts"
    top_k_attr_name: str = "top_k"
    fused_experts: bool = False


@dataclass
class OlmoeObserverHookConfig(MoETransformerObserverConfig):
    module_class_name_to_hook_regex: Optional[str] = "OlmoeSparseMoeBlock"
    num_experts_attr_name: str = "gate.num_experts"
    top_k_attr_name: str = "gate.top_k"
    fused_experts: bool = False


OBSERVER_CONFIG_REGISTRY = {
    "Qwen3MoeForCausalLM": Qwen3MoEObserverHookConfig,
    "DeepseekV2ForCausalLM": DeepSeekMoEObserverHookConfig,
    "Ernie4_5_MoEForCausalLM": Ernie4_5MoEObserverHookConfig,
    "Ernie4_5_MoeForCausalLM": Ernie4_5MoEObserverHookConfig,
    "OlmoeForCausalLM": OlmoeObserverHookConfig,
}
