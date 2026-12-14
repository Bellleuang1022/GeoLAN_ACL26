# GeoLAN_ACL26
For paper: GeoLAN: Geometric Learning of Latent Explanatory Directions in Large Language Models (ACL 2026).

GeoLAN is a representation-geometry regularizer for decoder-only language models. Instead of applying a uniform weight penalty such as L2 regularization, it constrains learned token and attention geometry through two auxiliary losses:

- **KT-CW**: encourages isotropic token representations by matching sampled projection energies toward a uniform distribution.
- **KT-Attn**: encourages distributed attention patterns by maximizing the spectral entropy of sampled query/key attention submatrices.

This repository contains the training code, evaluation suite, and analysis tools for comparing GeoLAN with an unregularized baseline and standard weight decay.

## Research conditions

| Condition | Objective | Regularization |
|---|---|---|
| Baseline | Cross-entropy language modeling | None |
| Control | Cross-entropy language modeling | L2 weight decay (`weight_decay: 0.10`) |
| GeoLAN | Cross-entropy + geometric losses | `lambda1 = 0.001`, `lambda2 = 0.01`; weight decay disabled |

The experiments use C4 and compare Gemma 3 (1B, 4B, 12B, and 27B), LLaMA 3 8B, and, in additional runs, Qwen3 8B. Results are reported across seeds `42`, `128`, `1008`, and `3407`.

## Repository layout

```text
GeoLan_ACL/
├── code/GeoLAN/
│   ├── configs/
│   │   ├── train/          # Baseline, control, and GeoLAN YAML configs
│   │   ├── eval/           # Five evaluation experiment configs
│   │   ├── ablations/      # Attention-only, CW-only, and lambda schedules
│   │   └── accelerate/     # DDP, FSDP, and DeepSpeed launch configs
│   └── src/
│       ├── trainer.py      # Training loop and checkpoint management
│       ├── train_from_yaml.py
│       ├── dataloader.py
│       ├── losses/         # KT-CW and KT-Attn implementations
│       └── eval/           # Evaluation implementations
├── output/                 # Checkpoints, evaluation outputs, and logs
├── data/                   # Data links and seed-specific parquet shards
```

## Evaluation suite

| Experiment | Purpose |
|---|---|
| Exp1 | Grain discovery and decomposability using PCA, ICA, and linear probes |
| Exp2 | Hallucination and semantic drift under meaning-preserving perturbations |
| Exp3 | Direct anisotropy measurements including IsoScore and cone concentration |
| Exp4 | Causal tracing and activation patching for task faithfulness |
| Exp5 | Spurious-correlation and bias evaluation on HANS, BBQ, CrowS-Pairs, and StereoSet |

Relevant datasets are listed in [`data/datalink.txt`](data/datalink.txt).

## Environment setup

The project is designed for a SLURM cluster with CUDA GPUs. A local environment can be created as follows:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r env/requirements.txt

# Optional, recommended for supported Transformers attention backends
python -m pip install flash-attn --no-build-isolation
python -m pip install deepspeed
```

Before training, verify GPU, PyTorch, Transformers, Accelerate, DeepSpeed, Flash Attention, and configuration availability:

## Data preparation

Training consumes pre-tokenized C4 parquet shards:

```text
data/c4/<model_dir>/parquet/
```

The preparation entry points are:

```bash
python code/data/prepare_c4.py --help
python code/data/prepare_data.py --help
```

## Ablations

The ablation configs cover:

- CW regularization only
- Attention regularization only
- Constant versus annealed lambda scheduling

See [`code/GeoLAN/configs/ablations/`](code/GeoLAN/configs/ablations/).

## Key implementation details

- KT-CW normalizes sampled token states and uses a stochastic Wolff-style projection estimator by default.
- KT-Attn samples query/key positions and applies a spectral-entropy penalty to small attention submatrices, avoiding a full `T x T` attention tensor.
- GeoLAN losses are applied layerwise across all transformer layers.
- Lambda values are warmed up over a configurable number of training steps.
- Automatic checkpoint resume and Hugging Face-compatible `hf_final/` output are supported.


## Citation

Please cite the associated paper:

```bibtex
@inproceedings{pan-woodard-2026-geolan,
    title = "{G}eo{LAN}: Geometric Learning of Latent Explanatory Directions in Large Language Models",
    author = "Pan, Tianyu  and
      Woodard, Damon L.",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.271/",
    doi = "10.18653/v1/2026.findings-acl.271",
    pages = "5493--5521",
    ISBN = "979-8-89176-395-1"
}
```

