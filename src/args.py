from dataclasses import dataclass, field
import dotenv
import os

from scoring import apply_paper_criterion_defaults

dotenv.load_dotenv()


@dataclass
class RunArgs:
    seed: int = field(default=42, metadata={"help": "Random seed for reproducibility."})  # 11, 99
    debug: bool = field(
        default=False, metadata={"help": "Enable debug mode for more verbose output."}
    )
    profile: bool = field(
        default=True, metadata={"help": "Enable profiling prior to run to avoid OOM."}
    )
    run_observer_only: bool = field(
        default=False,
        metadata={"help": "Whether to only run the observer to collect activation data."},
    )
    do_eval: bool = field(
        default=True,
        metadata={"help": "Whether to run evaluation after pruning experts."},
    )
    smoke_test: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to run a smoke test on the pruned model to ensure it works "
                "as expected prior to saving"
            )
        },
    )
    artifacts_root: str = field(
        default="artifacts",
        metadata={
            "help": (
                "Root directory for saved run artifacts. Defaults to 'artifacts'."
            )
        },
    )
    results_subdir: str = field(
        default="",
        metadata={
            "help": (
                "Optional extra relative subdirectory inserted after "
                "artifacts_root/model/dataset for this run."
            )
        },
    )


@dataclass
class ModelArgs:
    model_name: str = field(
        default="Qwen/Qwen3-30B-A3B",
        metadata={
            "help": "Name of the model to use.",
            # "choices": [
            #     "Qwen/Qwen3-30B-A3B",
            #     "allenai/OLMoE-1B-7B-0125",
            #     "allenai/OLMoE-1B-7B-0125-Instruct",
            #     "baidu/ERNIE-4.5-21B-A3B-PT",
            #     "deepseek-ai/DeepSeek-V2-Lite-Chat",
            #     "Qwen/Qwen3-30B-A3B-Instruct-2507",
            # ],
        },
    )
    num_experts_per_tok_override: int | None = field(
        default=None,
        metadata={
            "help": (
                "Override the number of experts per token. If None, uses the model's "
                "default number of experts per token."
            )
        },
    )


@dataclass
class DatasetArgs:
    dataset_name: str = field(
        default="theblackcat102/evol-codealpaca-v1",
        metadata={
            "help": (
                "Name of the calibration dataset to use."
            ),
        },
    )
    dataset_config_name: str = field(
        default="all", metadata={"help": "Configuration name of the dataset."}
    )
    split: str = field(default="train", metadata={"help": "Dataset split to use."})
    shuffle: bool = field(
        default=True, metadata={"help": "Whether to shuffle the dataset."}
    )
    # for SFT only
    dataset_test_split: str = field(default="test", metadata={"help": "Dataset split to use for evaluation."})


@dataclass
class ObserverArgs:
    samples_per_category: int = 1024
    split_by_category: bool = False
    select_only_categories: list[str] | str | None = field(
        default=None,
        metadata={
            "help": (
                "List of categories to select for observation. If None, all categories "
                "are selected."
            )
        },
    )
    model_max_length: int | None = 4096
    return_vllm_tokens_prompt: bool = False
    truncate: bool = False
    overwrite_observations: bool = field(
        default=False,
        metadata={"help": "Whether to overwrite existing observer data files."},
    )
    output_file_name: str = field(
        default=f"observations_1024_cosine.pt",
        metadata={"help": "Name of the output file for observer data."},
    )
    pruning_metrics_to_record: list[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Optional subset of release pruning metrics to record. If empty, "
                "the selected MAN/MSAN/custom unified score is recorded."
            )
        },
    )
@dataclass
class CompressionArgs:
    compression_ratio: float | None = field(
        default=0.5,
        metadata={
            "help": (
                "Fraction of experts to prune per MoE layer. If None, "
                "--n-experts-to-prune must be set."
            )
        },
    )


@dataclass
class EvalArgs:
    use_server: bool = field(
        default=True,
        metadata={
            "help": "Whether to use a vllm server for evaluation. If False, uses hf backends."
        },
    )
    greedy: bool = field(
        default=True,
        metadata={
            "help": "Whether to use greedy decoding for evaluation. If False, uses sampling."
        },
    )
    temperature: float = field(
        default=0.7,
        metadata={
            "help": "Temperature for sampling during evaluation. Ignored if greedy=True."
        },
    )
    top_p: float = field(
        default=0.8,
        metadata={"help": "Top-p value for nucleus sampling during evaluation. Ignored if greedy=True."},
    )
    top_k: int = field(
        default=20,
        metadata={
            "help": "Top-k value for top-k sampling during evaluation. Ignored if greedy=True."
        },
    )
    min_p: float = field(
        default=0.00,
        metadata={
            "help": "Minimum probability for sampling during evaluation. Ignored if greedy=True."
        },
    )
    results_dir: str | None = field(
        default=None,
        metadata={
            "help": (
                "Directory to save evaluation results. If None, results are saved "
                "in artifacts/model_name directory."
            )
        },
    )
    run_lm_eval: bool = field(
        default=True,
        metadata={"help": "Whether to run lm-eval on the pruned model."},
    )
    run_evalplus: bool = field(
        default=True,
        metadata={"help": "Whether to run evaluation using evalplus."},
    )
    run_livecodebench: bool = field(
        default=True,
        metadata={"help": "Whether to run evaluation using livecodebench."},
    )
    run_wildbench: bool = field(
        default=False,
        metadata={"help": "Whether to run evaluation using wildbench."},
    )
    run_math: bool = field(
        default=False,
        metadata={"help": "Whether to run evaluation using math tasks."},
    )
    math_datasets: list[str] = field(
        default_factory=lambda: ["gsm8k", "math_500"],
        # default_factory=lambda: ["math_500"],
        metadata={"help": "List of math datasets to run via evalscope."},
    )
    eval_max_length: int | None = field(
        default=2048,
        metadata={
            "help": (
                "Maximum new tokens to generate during evaluation (lm-eval, evalplus, math, vLLM server). "
                "This controls the completion length; does not auto-clamp to model config."
            )
        },
    )
    eval_model_max_length: int | None = field(
        default=4096,
        metadata={
            "help": (
                "Optional context length cap for evaluation (used as max_length/model_max_length and vLLM max_model_len). "
                "If None, falls back to ObserverArgs.model_max_length."
            )
        },
    )

    lm_eval_tasks: list[str] = field(
        default_factory=lambda: [
            "winogrande",
            "arc_challenge",
            "arc_easy",
            "boolq",
            "hellaswag",
            "mmlu",
            "openbookqa",
            "rte",
        ],
        metadata={
            "help": "List of tasks to evaluate on using lm-eval.",
        },
    )
    evalplus_tasks: list[str] = field(
        default_factory=lambda: [
            "mbpp",
            "humaneval",
        ],
        metadata={
            "help": "List of tasks to evaluate on using evalplus.",
        },
    )
    evalplus_batch_size: int | None = field(
        default=64,
        metadata={
            "help": (
                "Batch size to use for evalplus codegen. If None, uses evalplus default "
                "(min(n_samples, 32)); set explicitly to control GPU memory."
            )
        },
    )
    lm_eval_apply_chat_template: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to apply the tokenizer chat template when running lm-eval. "
                "Enable for instruction/chat models."
            )
        },
    )
    lm_eval_num_fewshot: int = field(
        default=0,
        metadata={
            "help": "Number of few-shot examples to use for lm-eval tasks.",
        },
    )
    lm_eval_fewshot_as_multiturn: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, format few-shot examples as multi-turn conversations when applying chat templates."
            )
        },
    )
    server_log_file_name: str = field(
        default="server.log"
        if os.environ.get("SERVER_LOG_FILE_NAME") is None
        else os.environ["SERVER_LOG_FILE_NAME"],
        metadata={
            "help": "Name of the log file for the evaluation server.",
        },
    )
    vllm_port: int = field(
        default=8000,
        metadata={
            "help": "Port number for vLLM serve"
        },
    )
    force_hf_online: bool = field(
        default=True,
        metadata={
            "help": (
                "If True, unset HF offline env vars (HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE/"
                "HF_DATASETS_OFFLINE) for the vLLM server subprocess so it can download missing files."
            )
        },
    )
    parallel_tasks: int = field(
        default=32,
        metadata={
            "help": "Number of parallel tasks to run during evalplus evaluation."
        },
    )
    wildbench_num_threads: int | None = field(
        default=4,
        metadata={
            "help": "Override HELM num_threads for WildBench. If None, use HELM default (4)."
        },
    )

@dataclass
class PruneArgs:
    overwrite_pruned_model: bool = field(
        default=False,
        metadata={
            "help": "Whether to overwrite existing pruned model files."
        },
    )
    prune_method: str = field(
        default="msan",
        metadata={
            "help": (
                "Expert scoring criterion. Paper-facing names are 'man' for "
                "Mean Activation Norm S(1,0,1), 'msan' for Mean Squared "
                "Activation Norm S(1,0,2), and 'unified' for custom S(b,alpha,beta)."
            ),
            "choices": [
                "man",
                "msan",
                "unified",
            ]
        },
    )
    unified_alpha: float = field(
        default=0.0,
        metadata={
            "help": (
                "Gate-weight exponent alpha in the unified score S(b,alpha,beta). "
                "Only fixed gate weights are exposed in this release."
            )
        },
    )
    unified_beta: float = field(
        default=2.0,
        metadata={
            "help": (
                "Activation-norm exponent beta in the unified score "
                "S(b,alpha,beta). MAN uses beta=1 and MSAN uses beta=2."
            )
        },
    )
    unified_b: int = field(
        default=1,
        metadata={
            "help": (
                "Frequency-normalization switch b in S(b,alpha,beta). "
                "b=1 averages over routed tokens; b=0 keeps the total routed-token sum."
            ),
            "choices": [0, 1],
        },
    )
    unified_router_weight_source: str = field(
        default="fixed",
        metadata={
            "help": (
                "Gate-weight source for the custom unified score. This release "
                "keeps the fixed path used by the pruning implementation."
            ),
            "choices": ["fixed"],
        },
    )
    n_experts_to_prune: int | None = field(
        default=None,
        metadata={
            "help": (
                "Number of experts to remove per MoE layer. If None, use "
                "--compression-ratio."
            )
        },
    )

    def __post_init__(self) -> None:
        apply_paper_criterion_defaults(self)
        if int(self.unified_b) not in {0, 1}:
            raise ValueError("unified_b must be 0 or 1.")
        self.unified_b = int(self.unified_b)
        self.unified_alpha = float(self.unified_alpha)
        self.unified_beta = float(self.unified_beta)
        self.unified_router_weight_source = "fixed"
