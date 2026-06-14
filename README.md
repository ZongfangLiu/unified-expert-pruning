<div align="center">

# How to Score Experts for One-Shot MoE Expert Pruning

### A Unified Formulation and Selection Principle

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/transformers-5.0.0-orange" alt="Transformers 5.0.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-black" alt="License: Apache 2.0"></a>
</p>

</div>

This is the release code for our one-shot MoE expert-pruning study. The code path here is intentionally narrow: run one calibration pass, score every expert inside each MoE layer, remove the lowest-scoring experts uniformly per layer, save a normal Hugging Face checkpoint, and optionally evaluate it.

The paper's main point is not that one expert score always wins. Expert scores keep or remove three kinds of information: how often an expert is routed to, how strongly the router gates it, and how large the expert output is. For task-agnostic pruning, where the pruned model should stay balanced across many downstream tasks, our experiments favor scores that average over the tokens already routed to an expert and drop the gate weight. In this release, that means **MAN** and **MSAN** are the recommended starting points.

## Score

For expert `j` in one MoE layer, the unified score is

```math
S_j(b,\alpha,\beta)
= \frac{1}{N_j^b}
  \sum_{t=1}^{M}
  \mathbf{1}[j \in \mathcal{E}_t]\,
  g_{j,t}^{\alpha}\,
  \lVert f_{j,t} \rVert_2^{\beta},
\qquad
N_j = \sum_{t=1}^{M}\mathbf{1}[j \in \mathcal{E}_t].
```

`M` is the number of calibration tokens, `\mathcal{E}_t` is the top-k routed expert set for token `t`, `g_{j,t}` is the selected router weight, and `f_{j,t}` is expert `j`'s output on that token.

The hyperparameters choose what information the score keeps:

| Parameter | Meaning |
| --- | --- |
| `b=0` | keep routing frequency through a routed-token sum |
| `b=1` | average over routed tokens, suppressing raw routing frequency |
| `alpha=0` | ignore gate weights |
| `alpha>0` | keep gate-weight information |
| `beta=0` | routing/gate-only score |
| `beta=1` | activation norm |
| `beta=2` | squared activation norm |

The two task-agnostic criteria exposed by name are:

| Criterion | Formula | CLI name |
| --- | --- | --- |
| Mean Activation Norm | `MAN = S(1, 0, 1)` | `man` |
| Mean Squared Activation Norm | `MSAN = S(1, 0, 2)` | `msan` |

`msan` is the default in the wrapper. `man` is also a good task-agnostic choice.

## What The Code Does

| Path | Purpose |
| --- | --- |
| `src/prune.py` | Main pruning entry point: load model, collect calibration scores, prune, save artifacts |
| `src/observer.py` | MoE forward hooks that compute the unified score per expert |
| `src/scoring.py` | Paper-facing names: `man`, `msan`, and custom `unified` |
| `src/run_utils.py` | Dataset preparation, observer reuse, and artifact paths |
| `src/eval.py` | Evaluation runner for lm-eval, EvalPlus, LiveCodeBench, math, and WildBench |
| `src/args.py` | CLI dataclasses |
| `experiments/unified-cli.sh` | End-to-end prune-then-evaluate wrapper |
| `experiments/eval.sh` | Evaluate an existing pruned checkpoint |
| `scripts/command_unified.sh` | Small batch of example runs |
| `config/` | WildBench configuration templates |

The pruning step physically removes experts and shrinks the router, so the output directory can be loaded as a normal Hugging Face checkpoint.

## Installation

```bash
bash scripts/build.sh
source .venv/bin/activate
```

The build script creates or reuses `.venv`, installs this package, and installs the evaluation dependencies by default. For a pruning-only environment:

```bash
INSTALL_EVAL_EXTRAS=false bash scripts/build.sh
source .venv/bin/activate
```

Model weights should already be available in your Hugging Face cache or passed as a local checkpoint path; the pruning script loads models with local-file mode. Calibration datasets are loaded through the registered dataset processors in `src/data.py`.

## Quick Start

### Task-agnostic pruning with MSAN

For a general-purpose pruned model, start with MSAN. It is gate-free and routed-token averaged, which is exactly the setting the paper finds better for task-agnostic pruning.

```bash
bash experiments/unified-cli.sh \
  0,1 \
  Qwen/Qwen3-30B-A3B-Instruct-2507 \
  msan \
  0.25 \
  42 \
  allenai/c4 \
  128
```

Arguments:

```text
1  CUDA device list
2  Hugging Face model name or local checkpoint
3  criterion: man, msan, or unified
4  pruning ratio, applied per MoE layer
5  seed
6  calibration dataset
7  number of calibration samples
```

The wrapper writes pruned checkpoints under:

```text
artifacts/unified/<model>/<dataset>/samples_<N>/pruned_models/<criterion>-seed_<seed>_sample<N>-<ratio>/
```


### Custom unified score

Use `unified` when you want to set `b`, `alpha`, and `beta` directly:

```bash
python src/prune.py \
  --model-name Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --dataset-name allenai/c4 \
  --samples-per-category 128 \
  --compression-ratio 0.25 \
  --prune-method unified \
  --unified-b 1 \
  --unified-alpha 0 \
  --unified-beta 2 \
  --do-eval false \
  --profile false
```

That command is equivalent to MSAN. Changing `--unified-beta 1` gives MAN. If you are pruning for a specific capability and the calibration set is matched to that capability, scores with `b=0` or `alpha>0` retain more routing and gate information.

## Evaluation

Evaluate a saved checkpoint directly:

```bash
python src/eval.py \
  --model-name artifacts/unified/Qwen3-30B-A3B-Instruct-2507/c4/samples_128/pruned_models/msan-seed_42_sample128-0.250 \
  --seed 42 \
  --use-server true \
  --vllm_port 8100 \
  --run-lm-eval true \
  --run-evalplus true \
  --run-livecodebench true \
  --run-math true \
  --run-wildbench false
```

Or use the shell wrapper:

```bash
bash experiments/eval.sh \
  artifacts/unified/Qwen3-30B-A3B-Instruct-2507/c4/samples_128/pruned_models/msan-seed_42_sample128-0.250 \
  42 \
  8100 \
  eval.log
```

## Output Files

Each pruned checkpoint directory contains the standard Hugging Face model files plus:

| File | Description |
| --- | --- |
| `pruned_experts.json` | Expert ids removed from each MoE layer |
| `prune_args.yaml` | Arguments needed to reproduce the run |
| `timing.json` | Calibration, pruning, save, and total runtime |
| `eval_vllm/` or `eval_hf/` | Evaluation outputs, when evaluation is run |

Observer files are cached under the same artifact tree, so rerunning the same criterion, seed, dataset, and sample count can skip the calibration pass.

## Supported Models And Datasets

The current model helpers cover the architectures used in the release experiments:

| Family | Examples |
| --- | --- |
| Qwen3-MoE | `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| OLMoE | `allenai/OLMoE-1B-7B-0125`, `allenai/OLMoE-1B-7B-0125-Instruct` |
| ERNIE-4.5-MoE | `baidu/ERNIE-4.5-21B-A3B-PT` |
| DeepSeek-V2-Lite | `deepseek-ai/DeepSeek-V2-Lite-Chat` |


## Acknowledgement

This release builds on open-source MoE pruning and evaluation infrastructure. We thank the original authors for making their implementations available.

## License

This repository is released under the Apache 2.0 License. See `LICENSE`.
