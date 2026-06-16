<div align="center">

# How to Score Experts for One-Shot MoE Expert Pruning

### A Unified Formulation and Selection Principle

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/transformers-5.0.0-orange" alt="Transformers 5.0.0"></a>
  <a href="https://arxiv.org/abs/2606.15716"><img src="https://img.shields.io/badge/arXiv-2606.15716-b31b1b" alt="arXiv:2606.15716"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-black" alt="License: Apache 2.0"></a>
</p>

</div>

This repo accompanies our [paper](https://arxiv.org/abs/2606.15716) on one-shot pruning for MoE language models. The question we focus on is practical: after one calibration pass, how should experts be scored before pruning?

We view existing scores through three signals: how often an expert is routed to, how much gate weight it receives, and how large its output is. We also provide a clean selection principle. For task-agnostic pruning, routed-token averages without gate weights are usually the better choice; in this repo, that means **MAN** and **MSAN**. For task-specific pruning, matched calibration data can make routing frequency and gate weights useful. The code implements these criteria, removes the lowest-scoring experts per layer, and saves a standard Hugging Face checkpoint.

## Score

For expert <em>j</em> in one MoE layer, the unified score is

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

Here, <em>M</em> is the number of calibration tokens, <em>E</em><sub>t</sub> is the top-k routed expert set for token <em>t</em>, <em>g</em><sub>j,t</sub> is the selected router weight, and <em>f</em><sub>j,t</sub> is expert <em>j</em>'s output on that token.

The hyperparameters choose what information the score keeps:

| Parameter | Meaning |
| --- | --- |
| <em>b</em> = 0 | keep routing frequency through a routed-token sum |
| <em>b</em> = 1 | average over routed tokens, suppressing raw routing frequency |
| <em>&alpha;</em> = 0 | ignore gate weights |
| <em>&alpha;</em> &gt; 0 | keep gate-weight information |
| <em>&beta;</em> = 0 | routing/gate-only score |
| <em>&beta;</em> = 1 | activation norm |
| <em>&beta;</em> = 2 | squared activation norm |

The two task-agnostic criteria exposed by name are:

| Criterion | Formula | CLI name |
| --- | --- | --- |
| Mean Activation Norm | MAN = S(1, 0, 1) | `man` |
| Mean Squared Activation Norm | MSAN = S(1, 0, 2) | `msan` |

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

Use `unified` when you want to set <em>b</em>, <em>&alpha;</em>, and <em>&beta;</em> directly:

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

That command is equivalent to MSAN. Changing `--unified-beta 1` gives MAN. If you are pruning for a specific capability and the calibration set is matched to that capability, scores with <em>b</em> = 0 or <em>&alpha;</em> &gt; 0 retain more routing and gate information.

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

## Citation

If this repository or paper is useful for your work, please cite:

```bibtex
@misc{liu2026scoreexpertsoneshotmoe,
      title={How to Score Experts for One-Shot MoE Expert Pruning: A Unified Formulation and Selection Principle},
      author={Zongfang Liu and Jinghui Zhang and Zijian Ma and Guangyi Chen and Xin Yuan},
      year={2026},
      eprint={2606.15716},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.15716},
}
```

## License

This repository is released under the Apache 2.0 License. See `LICENSE`.
