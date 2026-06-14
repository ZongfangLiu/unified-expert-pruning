from __future__ import annotations
import time
import logging
import dataclasses
import pathlib
from typing import Any
import gc
import yaml
import json

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser

from accelerate.utils import set_seed
from accelerate.hooks import remove_hook_from_module


from run_utils import record_activations, smoke_test, create_results_directory
from args import (
    RunArgs,
    ModelArgs,
    EvalArgs,
    PruneArgs,
    ObserverArgs,
    DatasetArgs,
    CompressionArgs,
)
from model_util import (
    get_moe,
    patched_model_map,
    resolve_model_attrs,
    should_trust_remote_code,
)
from scoring import (
    observer_metric_for_method,
    prune_method_slug,
    paper_score_hparams,
    saliency_key_for_method,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def _prune_method_with_hparams(prune_args: PruneArgs) -> str:
    return prune_method_slug(prune_args)


def _duration_payload(seconds: float) -> dict[str, float]:
    seconds = float(seconds)
    return {
        "seconds": seconds,
        "hours": seconds / 3600.0,
    }


def _record_duration(timing: dict[str, Any], name: str, seconds: float) -> None:
    timing.setdefault("durations", {})[name] = _duration_payload(seconds)


def _write_timing_json(
    pruned_model_dir: pathlib.Path,
    timing: dict[str, Any],
    run_start_perf: float,
) -> None:
    total_seconds = time.perf_counter() - run_start_perf
    _record_duration(timing, "total_prune_pipeline_excluding_eval", total_seconds)
    timing["total_seconds"] = total_seconds
    timing["total_hours"] = total_seconds / 3600.0
    timing["finished_unix_time"] = time.time()

    timing_path = pruned_model_dir / "timing.json"
    with open(timing_path, "w") as f:
        json.dump(timing, f, indent=2)
    logger.info(f"Timing report saved to {timing_path}")


def dump_args_to_yaml(
    pruned_model_dir: pathlib.Path,
    run_args: RunArgs,
    ds_args: DatasetArgs,
    obs_args: ObserverArgs,
    model_args: ModelArgs,
    eval_args: EvalArgs,
    prune_args: PruneArgs,
    compression_args: CompressionArgs,
):
    """Dump all arguments to a YAML file."""
    all_args = {
        "run_args": dataclasses.asdict(run_args),
        "ds_args": dataclasses.asdict(ds_args),
        "obs_args": dataclasses.asdict(obs_args),
        "model_args": dataclasses.asdict(model_args),
        "eval_args": dataclasses.asdict(eval_args),
        "prune_args": dataclasses.asdict(prune_args),
        "compression_args": dataclasses.asdict(compression_args),
    }

    def convert_paths_to_str(data):
        if isinstance(data, dict):
            return {k: convert_paths_to_str(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [convert_paths_to_str(i) for i in data]
        elif isinstance(data, pathlib.Path):
            return str(data)
        else:
            return data

    serializable_args = convert_paths_to_str(all_args)

    output_path = pruned_model_dir / "prune_args.yaml"
    with open(output_path, "w") as f:
        yaml.dump(serializable_args, f, default_flow_style=False)
    logger.info(f"All arguments saved to {output_path}")


def prune(
    observer_data,
    model,
    tokenizer,
    run_args,
    prune_args,
    n_experts_to_prune,
    pruned_model_dir,
    timing: dict[str, Any] | None = None,
):
    """
    Prune experts uniformly in each MoE layer using the selected paper score.
    """
    prune_start = time.perf_counter()
    model_attrs = None
    pruned_experts_info: dict[str, list[int]] = {}

    for layer in observer_data:
        if "expert_proba" not in observer_data[layer]:
            # Calculate expert probabilities if not already present
            observer_data[layer]["expert_proba"] = (
                observer_data[layer]["expert_frequency"]
                / observer_data[layer]["total_tokens"]
            )

    selection_mutation_start = time.perf_counter()
    for layer in tqdm(observer_data, "Pruning layers..."):
        num_experts = observer_data[layer]["expert_frequency"].shape[0]
        prune_method = saliency_key_for_method(prune_args.prune_method)
        saliency_data = observer_data[layer].get(prune_method)
        if saliency_data is None:
            raise ValueError(
                f"Prune method {prune_args.prune_method} not found in observer data for layer {layer}. "
                f"Available keys: {list(observer_data[layer].keys())}"
            )
        _, experts_to_prune = torch.topk(
            saliency_data,
            n_experts_to_prune,
            largest=False,
        )

        retained_expert_indicies = [
            i for i in range(num_experts) if i not in experts_to_prune
        ]
        pruned_experts_info[str(layer)] = [int(idx) for idx in experts_to_prune.tolist()]
        # Physically remove the lowest-scoring experts and shrink the router.
        moe = get_moe(model, layer)
        model_attrs = resolve_model_attrs(model, moe)
        if not model_attrs["fused"]:
            all_experts = getattr(moe, model_attrs["experts"])
            retained_experts = [all_experts[i] for i in retained_expert_indicies]
            retained_experts = torch.nn.ModuleList(retained_experts)
            setattr(moe, model_attrs["experts"], retained_experts)

            # prune router
            router = getattr(moe, model_attrs["router"])
            router.weight.data = router.weight.data[retained_expert_indicies, :]
            if getattr(router, "bias", None):
                router.bias.data = router.bias.data[retained_expert_indicies]
            router.out_features = len(retained_expert_indicies)
            if hasattr(router, "e_score_correction_bias"):
                router.e_score_correction_bias.data = (
                    router.e_score_correction_bias.data[retained_expert_indicies]
                )
            setattr(moe, model_attrs["router"], router)
            # keep module metadata in sync to avoid routing past the pruned list
            if hasattr(moe, model_attrs["num_experts"]):
                setattr(moe, model_attrs["num_experts"], len(retained_expert_indicies))
            if hasattr(router, "num_experts"):
                router.num_experts = len(retained_expert_indicies)
        else:
            experts = getattr(moe, model_attrs["experts"])
            gate_proj_attr = model_attrs["gate_proj"]
            down_proj_attr = model_attrs["down_proj"]
            gate_proj = getattr(experts, gate_proj_attr)
            down_proj = getattr(experts, down_proj_attr)
            gate_proj.data = gate_proj.data[retained_expert_indicies]
            down_proj.data = down_proj.data[retained_expert_indicies]
            setattr(experts, gate_proj_attr, gate_proj)
            setattr(experts, down_proj_attr, down_proj)
            if hasattr(experts, "num_experts"):
                experts.num_experts = len(retained_expert_indicies)
            if hasattr(moe, model_attrs["num_experts"]):
                setattr(moe, model_attrs["num_experts"], len(retained_expert_indicies))
            elif hasattr(moe, "num_experts"):
                moe.num_experts = len(retained_expert_indicies)

            router = getattr(moe, model_attrs["router"])
            if hasattr(router, "weight") and router.weight is not None:
                router.weight.data = router.weight.data[retained_expert_indicies]
            if getattr(router, "bias", None) is not None:
                router.bias.data = router.bias.data[retained_expert_indicies]
            if hasattr(router, "out_features"):
                router.out_features = len(retained_expert_indicies)
            if hasattr(router, "num_experts"):
                router.num_experts = len(retained_expert_indicies)
            if hasattr(router, "top_k"):
                router.top_k = min(int(router.top_k), len(retained_expert_indicies))
            if hasattr(moe, "top_k"):
                moe.top_k = min(int(moe.top_k), len(retained_expert_indicies))
            if hasattr(router, "e_score_correction_bias"):
                router.e_score_correction_bias.data = (
                    router.e_score_correction_bias.data[retained_expert_indicies]
                )
            if hasattr(router, "moe_statics") and hasattr(
                router.moe_statics, "e_score_correction_bias"
            ):
                statics_bias = router.moe_statics.e_score_correction_bias
                if statics_bias is not None:
                    if statics_bias.data.ndim == 2:
                        statics_bias.data = statics_bias.data[:, retained_expert_indicies]
                    else:
                        statics_bias.data = statics_bias.data[retained_expert_indicies]
            setattr(moe, model_attrs["router"], router)

    selection_mutation_seconds = time.perf_counter() - selection_mutation_start
    if timing is not None:
        _record_duration(
            timing,
            "pruning_selection_and_model_mutation",
            selection_mutation_seconds,
        )

    # Patch config and dump.
    logger.info("Saving pruned model...")
    retained_experts = len(retained_expert_indicies)
    setattr(model.config, model_attrs["num_experts"], retained_experts)
    if model.__class__.__name__ == "Ernie4_5_MoeForCausalLM":  # remote-code verson
        model.config.moe_capacity = [
            retained_experts,
            retained_experts,
            retained_experts,
        ]

    pruned_model_dir.mkdir(parents=True, exist_ok=True)
    save_start = time.perf_counter()
    model.save_pretrained(pruned_model_dir)
    pruned_experts_path = pruned_model_dir / "pruned_experts.json"
    with open(pruned_experts_path, "w") as f:
        json.dump(pruned_experts_info, f, indent=2)
    logger.info(f"Pruned experts indices saved to {pruned_experts_path}")
    save_seconds = time.perf_counter() - save_start
    prune_seconds = time.perf_counter() - prune_start
    if timing is not None:
        _record_duration(timing, "pruned_model_save", save_seconds)
        _record_duration(timing, "pruning_total", prune_seconds)
    logger.info(
        f"Pruned model saved to {pruned_model_dir} in {save_seconds:.2f} seconds"
    )
    return pruned_model_dir


def get_pruned_model_dir(
    results_dir,
    n_experts_to_prune: str,
    total_experts: int,
    prune_args,
    seed: int,
    sample_size: int,
) -> pathlib.Path:
    # keep enough precision so 0.125 doesn't round to 0.12
    compression_ratio_str = f"{(n_experts_to_prune / total_experts):.3f}"
    pruned_model_name = _prune_method_with_hparams(prune_args)
    pruned_model_name += f"-seed_{seed}"
    if int(sample_size) != 1024:
        pruned_model_name += f"_sample{int(sample_size)}"
    pruned_model_name += f"-{compression_ratio_str}"
    pruned_model_dir = results_dir / "pruned_models" / pruned_model_name
    logger.info(f"Using seed {seed}, pruned model dir: {pruned_model_dir}")
    return pruned_model_dir


def main():
    run_start_perf = time.perf_counter()
    started_unix_time = time.time()
    parser = HfArgumentParser(
        (
            RunArgs,
            DatasetArgs,
            ObserverArgs,
            ModelArgs,
            EvalArgs,
            PruneArgs,
            CompressionArgs,
        )
    )
    run_args, ds_args, obs_args, model_args, eval_args, prune_args, compression_args = (
        parser.parse_args_into_dataclasses()
    )
    timing: dict[str, Any] = {
        "started_unix_time": started_unix_time,
        "durations": {},
        "notes": {
            "calibration": (
                "Time spent in record_activations(), including dataset loading, "
                "dataset processing, observer setup, forward passes, observer save, "
                "and final observation load. If observations already exist and "
                "overwrite_observations=false, this includes skip/load time rather "
                "than recomputation time."
            ),
            "total_prune_pipeline_excluding_eval": (
                "End-to-end unified pruning runtime through artifact writing, "
                "excluding optional evaluation."
            ),
        },
        "model_name": model_args.model_name,
        "dataset_name": ds_args.dataset_name,
        "prune_method": prune_args.prune_method,
        "observer_metric": observer_metric_for_method(prune_args.prune_method),
        "score_hyperparameters": paper_score_hparams(prune_args),
        "compression_ratio": compression_args.compression_ratio,
        "seed": run_args.seed,
        "samples_per_category": obs_args.samples_per_category,
        "observer_output_file_name": obs_args.output_file_name,
        "overwrite_observations": obs_args.overwrite_observations,
    }
    set_seed(run_args.seed)
    results_dir = create_results_directory(
        model_args.model_name,
        ds_args.dataset_name,
        run_args.artifacts_root,
        run_args.results_subdir,
    )

    # get local patched model if req'd
    model_name = patched_model_map(model_args.model_name)
    trust_remote_code = should_trust_remote_code(model_name)
    model_load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    # load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    _record_duration(timing, "initial_model_and_tokenizer_load", time.perf_counter() - model_load_start)
    # Log dtype/device to verify how parameters were loaded
    first_param = next(model.parameters())
    logger.info(f"Loaded model param dtype: {first_param.dtype}, device: {first_param.device}")
    # Inspect the first expert parameter if the architecture exposes MoE experts.
    try:
        for layer_idx, layer in enumerate(model.model.layers):
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            if experts is None:
                continue
            if hasattr(experts, "down_proj"):
                target_param = experts.down_proj
            else:
                target_param = experts[0].down_proj.weight
            logger.info(
                "model.layers.%d.mlp.experts down_proj dtype: %s, device: %s, shape: %s",
                layer_idx,
                target_param.dtype,
                target_param.device,
                tuple(target_param.shape),
            )
            break
    except Exception as e:
        logger.warning("Could not inspect an MoE expert parameter: %s", e)
    # record activations or load previously recorded activations
    logger.info(
        f"Running observer to collect activation data for model {model_args.model_name} on dataset {ds_args.dataset_name}."
    )
    if not obs_args.pruning_metrics_to_record:
        scoped_metrics = [observer_metric_for_method(prune_args.prune_method)]
        obs_args.pruning_metrics_to_record = scoped_metrics
        logger.info(
            "Scoping pruning observation metrics to: %s",
            obs_args.pruning_metrics_to_record,
        )
    calibration_start = time.perf_counter()
    observer_data = record_activations(
        model,
        tokenizer,
        run_args,
        model_args,
        ds_args,
        obs_args,
        results_dir,
        prune_args,
    )
    _record_duration(timing, "calibration", time.perf_counter() - calibration_start)
    if run_args.run_observer_only:
        logger.info(
            "Observer run completed. Exiting after collecting activation data since "
            "`run_observer_only` is set to True."
        )
        return

    
    # Move observer_data tensors to CPU so we can free the dispatched model cleanly.
    cpu_transfer_start = time.perf_counter()
    for layer in observer_data:
        for k, v in list(observer_data[layer].items()):
            if torch.is_tensor(v):
                observer_data[layer][k] = v.cpu()
    _record_duration(timing, "observer_data_cpu_transfer", time.perf_counter() - cpu_transfer_start)

    cleanup_start = time.perf_counter()
    remove_hook_from_module(model, recurse=True)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    _record_duration(timing, "dispatched_model_cleanup", time.perf_counter() - cleanup_start)

    reload_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        trust_remote_code=trust_remote_code,
        local_files_only=True,
        device_map=None,          # IMPORTANT
    )
    model.eval()
    _record_duration(timing, "prune_model_reload", time.perf_counter() - reload_start)
    # pruning
    logger.info("Start of pruning")
    total_experts = len(
        observer_data[next(iter(observer_data))]["expert_frequency"]
    )
    n_experts_to_prune = prune_args.n_experts_to_prune
    if n_experts_to_prune is None:
        if compression_args.compression_ratio is None:
            raise ValueError(
                "Either n_experts_to_prune or compression_ratio must be set for pruning."
            )
        else:
            # Calculate n_experts_to_prune from compression_ratio
            n_experts_to_prune = int(total_experts * compression_args.compression_ratio)
            logger.info(
                f"Calculated n_experts to prune: {n_experts_to_prune} from compression_ratio: {compression_args.compression_ratio}"
            )
    timing["total_experts"] = total_experts
    timing["n_experts_to_prune"] = n_experts_to_prune
    timing["n_experts_retained"] = total_experts - n_experts_to_prune

    pruned_model_dir = get_pruned_model_dir(
        results_dir,
        n_experts_to_prune,
        total_experts,
        prune_args,
        run_args.seed,
        obs_args.samples_per_category,
    )
    timing["pruned_model_dir"] = str(pruned_model_dir)
    if (
        pruned_model_dir.exists()
        and list(pruned_model_dir.glob("*.safetensors"))
        and not prune_args.overwrite_pruned_model
    ):
        timing["pruning_skipped_existing_artifact"] = True
        logger.info(
            f"Pruned model directory {pruned_model_dir} already exists and contains pruned model files. "
            "Skipping pruning step."
        )
    else:
        timing["pruning_skipped_existing_artifact"] = False
        logger.info(f"Pruning model to {total_experts - n_experts_to_prune} experts...")
        prune(
            observer_data,
            model,
            tokenizer,
            run_args,
            prune_args,
            n_experts_to_prune,
            pruned_model_dir,
            timing,
        )
        logger.info("pruning completed.")

        # smoke test
        if run_args.smoke_test:
            logger.info("Running smoke test on the pruned model...")
            try:
                smoke_test(model, tokenizer)
            except Exception as e:
                logger.error(f"Smoke test failed: {e}")
                pass

        tokenizer_save_start = time.perf_counter()
        tokenizer.save_pretrained(pruned_model_dir)
        _record_duration(timing, "tokenizer_save", time.perf_counter() - tokenizer_save_start)

        logger.info("Pruning completed.")

        args_dump_start = time.perf_counter()
        dump_args_to_yaml(
            pruned_model_dir,
            run_args,
            ds_args,
            obs_args,
            model_args,
            eval_args,
            prune_args,
            compression_args,
        )
        _record_duration(timing, "args_yaml_save", time.perf_counter() - args_dump_start)

    _write_timing_json(pruned_model_dir, timing, run_start_perf)

    # eval
    if run_args.do_eval:
        from eval import run_evaluate

        remove_hook_from_module(model, recurse=True)
        model.to("cpu")
        del model
        del observer_data
        torch.cuda.empty_cache()
        gc.collect()
        model_args.model_name = pruned_model_dir
        results_subdir = "eval_vllm" if eval_args.use_server else "eval_hf"
        run_evaluate(model_args, pruned_model_dir / results_subdir, eval_args, run_args.seed)


if __name__ == "__main__":
    main()
