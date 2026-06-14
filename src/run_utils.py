from __future__ import annotations

import logging
import os
import pathlib
import re
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from observer import OBSERVER_CONFIG_REGISTRY, MoETransformerObserver

try:
    from datasets import DownloadConfig, load_dataset
except ImportError:  # pragma: no cover - exercised only in minimal installs.
    DownloadConfig = None
    load_dataset = None

logger = logging.getLogger(__name__)


def str_to_directory_name(s: str) -> str:
    """Convert a string to a valid directory name."""
    return re.sub(r"[^\w\-_.]", "_", s)


def _download_config(*, local_files_only: bool):
    if DownloadConfig is None:
        raise ImportError(
            "The `datasets` package is required for calibration dataset loading."
        )
    return DownloadConfig(local_files_only=local_files_only)


def _normalize_results_subdir(results_subdir: str) -> tuple[str, ...]:
    if not results_subdir:
        return ()
    path = pathlib.Path(results_subdir)
    if path.is_absolute():
        raise ValueError("results_subdir must be a relative path.")
    cleaned_parts = []
    for part in path.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError("results_subdir must not contain '..'.")
        cleaned_parts.append(str_to_directory_name(part))
    return tuple(cleaned_parts)


def create_results_directory(
    model_name: str,
    dataset_name: str,
    artifacts_root: str = "artifacts",
    results_subdir: str = "",
) -> pathlib.Path:
    """Create the artifact directory for a calibration/pruning run."""
    model_clean = str_to_directory_name(model_name.split("/")[-1])
    dataset_clean = str_to_directory_name(dataset_name.split("/")[-1])

    results_dir = pathlib.Path(artifacts_root) / model_clean / dataset_clean
    extra_parts = _normalize_results_subdir(results_subdir)
    if extra_parts:
        results_dir = results_dir.joinpath(*extra_parts)

    if results_dir.exists():
        logger.warning("Directory '%s' already exists", results_dir)
    else:
        results_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Created artifacts directory: %s", results_dir)

    return results_dir


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _dataset_local_files_only() -> bool:
    if "UNIFIED_PRUNING_DATASETS_LOCAL_ONLY" in os.environ:
        return _env_flag("UNIFIED_PRUNING_DATASETS_LOCAL_ONLY")
    if _env_flag("UNIFIED_PRUNING_ALLOW_DATASET_DOWNLOADS"):
        return False
    return True


def _load_dataset_cached(*args, **kwargs):
    if load_dataset is None:
        raise ImportError(
            "The `datasets` package is required for calibration dataset loading."
        )
    cache_dir = os.environ.get("HF_DATASETS_CACHE")
    if cache_dir and "cache_dir" not in kwargs:
        kwargs["cache_dir"] = cache_dir
    kwargs.setdefault(
        "download_config",
        _download_config(local_files_only=_dataset_local_files_only()),
    )
    return load_dataset(*args, **kwargs)


def _load_dataset_remote(*args, **kwargs):
    if load_dataset is None:
        raise ImportError(
            "The `datasets` package is required for calibration dataset loading."
        )
    cache_dir = os.environ.get("HF_DATASETS_CACHE")
    if cache_dir and "cache_dir" not in kwargs:
        kwargs["cache_dir"] = cache_dir
    kwargs["download_config"] = _download_config(local_files_only=False)
    return load_dataset(*args, **kwargs)


def _hf_hub_cache_dir() -> pathlib.Path:
    cache_dir = os.environ.get("HF_HUB_CACHE")
    if cache_dir:
        return pathlib.Path(cache_dir).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return pathlib.Path(hf_home).expanduser() / "hub"
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home:
        return pathlib.Path(xdg_cache_home).expanduser() / "huggingface" / "hub"
    return pathlib.Path.home() / ".cache" / "huggingface" / "hub"


def _hf_dataset_snapshot_dir(dataset_name: str) -> pathlib.Path | None:
    repo_dir = _hf_hub_cache_dir() / f"datasets--{dataset_name.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return None

    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        revision = ref_main.read_text(encoding="utf-8").strip()
        if revision:
            snapshot_dir = snapshots_dir / revision
            if snapshot_dir.is_dir():
                return snapshot_dir

    candidates = sorted(
        (path for path in snapshots_dir.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    return None


def _known_local_dataset_spec(
    dataset_name: str, split: str
) -> tuple[str, dict[str, str | list[str]], str] | None:
    if split != "train":
        return None

    dataset_patterns: dict[str, tuple[str, tuple[str, ...]]] = {
        "allenai/c4": ("json", ("en/c4-train.00000-of-01024.json.gz",)),
        "allenai/tulu-3-sft-personas-math": ("parquet", ("data/train-*.parquet",)),
        "theblackcat102/evol-codealpaca-v1": ("json", ("train.jsonl",)),
    }
    loader_name_and_patterns = dataset_patterns.get(dataset_name)
    if loader_name_and_patterns is None:
        return None

    snapshot_dir = _hf_dataset_snapshot_dir(dataset_name)
    if snapshot_dir is None:
        return None

    loader_name, patterns = loader_name_and_patterns
    local_files: list[str] = []
    for pattern in patterns:
        matches = sorted(path for path in snapshot_dir.glob(pattern) if path.is_file())
        if not matches:
            return None
        local_files.extend(str(path) for path in matches)

    data_files: str | list[str]
    if len(local_files) == 1:
        data_files = local_files[0]
    else:
        data_files = local_files
    return loader_name, {"train": data_files}, "train"


def _load_known_local_first_dataset(dataset_name: str, split: str):
    local_spec = _known_local_dataset_spec(dataset_name, split)
    if local_spec is not None:
        loader_name, data_files, local_split = local_spec
        logger.info(
            "Loading dataset %s from local Hugging Face cache snapshot.",
            dataset_name,
        )
        return _load_dataset_cached(
            loader_name,
            data_files=data_files,
            split=local_split,
            streaming=False,
        )

    if dataset_name == "allenai/c4":
        logger.info(
            "No local cached C4 shard found for split=%s; falling back to remote shard.",
            split,
        )
        file_url = "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz"
        try:
            return _load_dataset_remote(
                "json",
                data_files={"train": file_url},
                split="train",
                streaming=False,
            )
        except Exception:
            if not (
                _env_flag("UNIFIED_PRUNING_C4_CANONICAL_FALLBACK")
            ):
                raise
            logger.warning(
                "Failed to load the remote C4 train shard; trying the canonical "
                "allenai/c4 config because the C4 canonical fallback is enabled."
            )
            return _load_dataset_remote(dataset_name, "en", split=split)

    if dataset_name in {
        "allenai/tulu-3-sft-personas-math",
        "theblackcat102/evol-codealpaca-v1",
    }:
        logger.info(
            "No local cached files found for dataset %s split=%s; falling back to remote dataset.",
            dataset_name,
            split,
        )
        return _load_dataset_remote(dataset_name, split=split)

    return None


def _load_observer_raw_dataset(dataset_name: str, split: str):
    known_dataset = _load_known_local_first_dataset(dataset_name, split)
    if known_dataset is not None:
        return known_dataset
    return _load_dataset_cached(dataset_name, split=split)


def _prepare_observer_batches(tokenizer, ds_args, obs_args):
    dataset_name = ds_args.dataset_name.strip()
    if not dataset_name:
        raise RuntimeError("No calibration dataset specified.")
    if "," in dataset_name:
        raise ValueError(
            "This release supports one calibration dataset per run; "
            "comma-separated dataset mixes are not supported."
        )

    logger.info(
        "Loading calibration dataset=%s split=%s",
        dataset_name,
        ds_args.split,
    )

    category_data_batches: dict[str, list[Any]] = {}
    from data import DATASET_REGISTRY

    try:
        raw_ds = _load_observer_raw_dataset(dataset_name, ds_args.split)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset '{dataset_name}': {e}") from e

    proc_cls = DATASET_REGISTRY.get(dataset_name)
    if proc_cls is None:
        raise ValueError(
            f"No DatasetProcessor registered for '{dataset_name}'. "
            f"Supported: {list(DATASET_REGISTRY.keys())}"
        )

    processor = proc_cls(
        dataset=raw_ds,
        tokenizer=tokenizer,
        max_input_len=obs_args.model_max_length,
        split=ds_args.split,
        split_by_category=obs_args.split_by_category,
        return_vllm_tokens_prompt=obs_args.return_vllm_tokens_prompt,
        truncate=obs_args.truncate,
        select_only_categories=obs_args.select_only_categories,
    )
    samples_per_category = obs_args.samples_per_category
    category_count = len(processor.select_only_categories or processor.categories)
    if obs_args.split_by_category and category_count > 0:
        samples_per_category = max(
            1, int((obs_args.samples_per_category + category_count - 1) / category_count)
        )
    dataset_category_batches = processor.get_processed_dataset(
        samples_per_category=samples_per_category,
    )
    dataset_batch_count = 0
    for category, items in dataset_category_batches.items():
        category_data_batches.setdefault(category, []).extend(items)
        dataset_batch_count += len(items)

    logger.info(
        "Prepared %d calibration batches from %d categories for dataset %s "
        "(samples_per_category=%d)",
        dataset_batch_count,
        len(dataset_category_batches),
        dataset_name,
        samples_per_category,
    )

    return category_data_batches


def record_activations(
    model,
    tokenizer,
    run_args,
    model_args,
    ds_args,
    obs_args,
    results_dir,
    prune_args=None,
):
    if not obs_args.split_by_category and not obs_args.overwrite_observations:
        f_name = results_dir / "all" / obs_args.output_file_name
        if f_name.exists():
            logger.info(
                "Observer data already exists at %s; loading it without dataset preprocessing.",
                f_name,
            )
            return torch.load(f_name, weights_only=False)

    category_data_batches = _prepare_observer_batches(tokenizer, ds_args, obs_args)
    if not category_data_batches:
        raise RuntimeError("No calibration batches were prepared.")
    logger.info(
        "Loaded and processed data for categories: %s",
        str(list(category_data_batches.keys())),
    )

    try:
        observer_config = OBSERVER_CONFIG_REGISTRY[model.__class__.__name__](
            pruning_metrics_to_record=obs_args.pruning_metrics_to_record,
            unified_alpha=(
                getattr(prune_args, "unified_alpha", 0.0)
                if prune_args is not None
                else 0.0
            ),
            unified_beta=(
                getattr(prune_args, "unified_beta", 2.0)
                if prune_args is not None
                else 2.0
            ),
            unified_b=(
                getattr(prune_args, "unified_b", 1)
                if prune_args is not None
                else 1
            ),
            unified_router_weight_source=(
                getattr(
                    prune_args,
                    "unified_router_weight_source",
                    "fixed",
                )
                if prune_args is not None
                else "fixed"
            ),
        )
    except KeyError as exc:
        raise ValueError(
            f"No observer configuration registered for model '{model.__class__.__name__}'. "
            f"Supported: {list(OBSERVER_CONFIG_REGISTRY.keys())}"
        ) from exc

    observer = MoETransformerObserver(model=model, hook_config=observer_config)

    if run_args.profile:
        with torch.no_grad():
            try:
                model_max_length = obs_args.model_max_length
                if model_max_length is None:
                    model_max_length = tokenizer.model_max_length
                logger.info("Profiling at model max length: %s.", model_max_length)
                text = "hello " * model_max_length
                tokenized = tokenizer(
                    [text],
                    return_tensors="pt",
                    truncation=True,
                    max_length=model_max_length,
                )
                tokenized = {k: v.to(model.device) for k, v in tokenized.items()}
                for _ in range(2):
                    _ = model(**tokenized)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to run model with max input length {model_max_length}: {exc}"
                ) from exc
        logger.info(
            "Model %s successfully loaded and profiled at max length %s.",
            model_args.model_name,
            model_max_length,
        )
        observer.reset()

    last_output_path = None
    with torch.no_grad():
        for category, cat_data in category_data_batches.items():
            logger.info("Processing category: %s...", category)
            cat_dir = results_dir / str_to_directory_name(category)
            cat_dir.mkdir(parents=True, exist_ok=True)
            f_name = cat_dir / obs_args.output_file_name
            last_output_path = f_name
            if f_name.exists() and not obs_args.overwrite_observations:
                logger.info(
                    "Category '%s' previously processed. Skipping to next category...",
                    category,
                )
                continue
            try:
                logger.info("No previous data found @ %s", f_name)
                for sample in tqdm(cat_data, desc=f"Processing {category} samples"):
                    model(sample.to(model.device))
            except Exception:
                logger.exception("Error processing category '%s'", category)
                logger.info("Saving partial results for category '%s'", category)
                observer.save_state(cat_dir / "partial.pkl")
                raise
            observer.save_state(cat_dir / obs_args.output_file_name)
            observer.reset()
            logger.info(
                "%s data processed and saved to %s",
                category,
                cat_dir / obs_args.output_file_name,
            )
    observer.close_hooks()
    if last_output_path is None:
        raise RuntimeError("No observer output path was produced.")
    with open(last_output_path, "rb") as f:
        observer_data = torch.load(f, weights_only=False)
    return observer_data


@torch.no_grad()
def smoke_test(model: nn.Module, tokenizer) -> None:
    """Run a short generation check on the pruned model."""
    prompt = "What is your name?"
    test_input = [
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        test_input,
        return_tensors="pt",
        add_generation_prompt=True,
        tokenize=True,
    ).to(model.device)
    outputs = model.generate(
        inputs,
        max_new_tokens=50,
        do_sample=True,
    )
    response = tokenizer.batch_decode(outputs, skip_special_tokens=False)
    logger.info("Smoke test response: %s", response[0])
