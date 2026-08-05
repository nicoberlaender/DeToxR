# DeToxR

**DeToxR** (Decision-support for Toxicology with Reasoning) adapts Group Relative Policy Optimization (GRPO) to emergency poly-substance intoxication prediction. An LLM is finetuned to fuse structured clinical variables and unstructured narratives, produce a diagnostic reasoning trace, and predict presence/absence across 14 substance classes.

The paper preprint is available at [arXiv](https://arxiv.org/abs/2603.29608).

This repository contains the code for training, inference, and evaluation. We do not have permission to publish the clinical dataset; place your own splits under `data/` as described below.

## Setup

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended. Training in the paper used a single NVIDIA A40.

## Data

Place the following Excel files in `data/`:

| File | Description |
|------|-------------|
| `data/train_split.xlsx` | Training split |
| `data/val_split.xlsx` | Validation split |
| `data/test_split.xlsx` | Test split |

Each row is one case. Required columns include analytics labels (`AnalyticsOpiates`, …), history flags (`HistoryOpiates`, …), demographics, vitals, symptom indicators, and free-text fields (`History`, `Physical`, `EKG findings`). Ground-truth substance labels are derived from the analytics columns.

Prompt templates live in `prompts/` (`system_prompt_poly_thinking.md`, `user_prompt_template_poly_thinking.md`).

## Train

Finetune a base LLM with GRPO (LoRA). The paper uses **Qwen3-4B-Instruct** as the backbone:

```bash
python scripts/run_grpo.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --config config/grpo_config.yaml
```

Optional overrides for data filenames (resolved under `data/` by default):

```bash
python scripts/run_grpo.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --config config/grpo_config.yaml \
  --train-file train_split.xlsx \
  --val-file val_split.xlsx \
  --test-file test_split.xlsx
```

Checkpoints are written under `models/grpo/`. Hyperparameters (LoRA rank, learning rate, group size, max steps, etc.) are set in `config/grpo_config.yaml`. Training optimizes a composite reward of sample-level F1 plus a format reward for valid `<reasoning>` and JSON outputs.

## Inference

Run batch inference on a split (default: `test`):

```bash
python scripts/run_inference.py \
  --model /path/to/checkpoint_or_base_model \
  --split test \
  --data-dir data \
  --output-dir results
```

Useful options: `--batch-size`, `--max-new-tokens`, `--temperature`, `--limit`.

Predictions are saved as JSON under `results/`, along with a metadata file.

## Evaluate

Score a predictions JSON against the corresponding ground-truth split:

```bash
python scripts/run_evaluation.py \
  --predictions results/<predictions>.json \
  --split test \
  --data-dir data \
  --output-dir evaluation
```

Metrics include micro/macro/weighted precision, recall, F1, Hamming loss, exact match, and related rates, plus history-divergence metrics when history columns are present.

### Bootstrap confidence intervals

Optional 95% bootstrap CIs:

```bash
python scripts/run_bootstrap_ci.py \
  --predictions results/<predictions>.json \
  --ground-truth data/test_split.xlsx \
  --output-dir evaluation \
  --n-iterations 10000
```

## Citation

If you use this code, please cite the DeToxR paper:

```bibtex
@misc{oberländer2026learningdiagnosticreasoningdecision,
      title={Learning Diagnostic Reasoning for Decision Support in Toxicology}, 
      author={Nico Oberländer and David Bani-Harouni and Tobias Zellner and Nassir Navab and Florian Eyer and Matthias Keicher},
      year={2026},
      eprint={2603.29608},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2603.29608}, 
}
```
