# InterQuant

**Interaction-Aware Full-Module Quantization of Vision–Language–Action Models**

InterQuant quantizes the vision encoder, language backbone and action expert of OpenPI's π₀.₅ policy. This repository includes post-training quantization, packed inference and closed-loop evaluation in the [LIBERO simulator](https://github.com/Lifelong-Robot-Learning/LIBERO).

## Overview

[![InterQuant architecture and calibration of the vision encoder, language backbone and action expert in π₀.₅](assets/overview.svg)](assets/overview.svg)

## Hugging Face weights

The first row is an [external reference from OpenPI](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md#results). We evaluated the four InterQuant releases separately in PyTorch on an RTX 4090 series GPU, using [compiled packed-fused inference](docs/EVALUATION.md#packed-fused-inference) over 2,000 episodes per release (500 per suite).

| π₀.₅ LIBERO | Spatial | Object | Goal | Long | Avg | Model files | Download |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| OpenPI 30k (officially reported) | 98.8% | 98.2% | 98.0% | 92.4% | 96.85% | [GCS files](https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_libero%2F&fields=items(name,size,mediaLink)) | [gcloud](#openpi-checkpoint) |
| 2-bit | 98.2% | 97.4% | 95.2% | 90.6% | 95.35% | [Hugging Face](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-2bit-Packed-Fused/tree/main) | [model.safetensors](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-2bit-Packed-Fused/resolve/main/model.safetensors?download=true) |
| 2.5-bit | 98.6% | 99.6% | 96.4% | 92.8% | 96.85% | [Hugging Face](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-2.5bit-Packed-Fused/tree/main) | [model.safetensors](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-2.5bit-Packed-Fused/resolve/main/model.safetensors?download=true) |
| 3-bit | 99.4% | 99.2% | 98.0% | 94.0% | 97.65% | [Hugging Face](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-3bit-Packed-Fused/tree/main) | [model.safetensors](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-3bit-Packed-Fused/resolve/main/model.safetensors?download=true) |
| 4-bit | 98.2% | 98.2% | 98.4% | 93.2% | 97.00% | [Hugging Face](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-4bit-Packed-Fused/tree/main) | [model.safetensors](https://huggingface.co/leoboy20/InterQuant-Pi05-LIBERO-4bit-Packed-Fused/resolve/main/model.safetensors?download=true) |

**For InterQuant inference, download the full bundle** with `hf download` below. The loader needs `bundle.json`, the tokenizer and normalization statistics alongside `model.safetensors`.

## Run a released policy

Use Linux, Python 3.11, Git, EGL and an NVIDIA SM89 GPU such as the RTX 4090. See [installation requirements](docs/INSTALL.md) for driver and system dependencies. Run the following commands in Bash from the repository root.

```bash
bash setup.sh
source .venv/bin/activate
source env.sh
```

[`setup.sh`](setup.sh) fetches pinned versions of [OpenPI](https://github.com/Physical-Intelligence/openpi) into `third_party/openpi/`, [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) into `third_party/libero/` and [LiftQuant](https://github.com/Heliulu/LiftQuant) into `third_party/LiftQuant/`. These directories appear after setup. `env.sh` configures Python imports and the paths to LIBERO's tasks, assets and initial states. In a new shell, repeat the two `source` commands.

Choose `BITS=2`, `2.5`, `3` or `4`. The released bundles run without the original OpenPI checkpoint or training demonstrations.

```bash
BITS=2
MODEL="InterQuant-Pi05-LIBERO-${BITS}bit-Packed-Fused"
BUNDLE="$PI05_MODEL_ROOT/hf/$MODEL"
hf download "leoboy20/$MODEL" --local-dir "$BUNDLE"
```

## Evaluate on LIBERO

The [evaluator](interquant/evaluation/libero.py) runs the policy and simulator locally. On multi-GPU machines, select the matching EGL device as described in the [evaluation guide](docs/EVALUATION.md).

Run one Spatial episode first:

```bash
python -m interquant evaluate --bundle "$BUNDLE" --packed-fused --suite libero_spatial \
  --tasks 1 --trials 1 --out "$PI05_MODEL_ROOT/results/smoke-${BITS}bit"
```

For the full benchmark, omit `--suite` to run Spatial, Object, Goal and Long (`libero_10`). Each suite has 10 tasks with 50 initial states per task.

```bash
OUT="$PI05_MODEL_ROOT/results/libero-${BITS}bit"
python -m interquant evaluate --bundle "$BUNDLE" --packed-fused --tasks 10 --trials 50 --out "$OUT"
python -m interquant finalize "$OUT"
```

Use a fresh output directory for each run. Each suite writes `trials.jsonl` and `summary.json`. The [finalizer](interquant/evaluation/results.py) validates all 2,000 episodes and writes `final_result.json`. The commands above run eagerly. To use the same compiled schedule as the table, follow the [packed-fused instructions](docs/EVALUATION.md#packed-fused-inference).

## Train and export a 2-bit quantized policy

Complete the [environment setup](docs/INSTALL.md) first. `PI05_MODEL_ROOT` defaults to `work/` in the repository. To use another disk, set it before sourcing `env.sh`.

### OpenPI checkpoint

**Convert the original π₀.₅ LIBERO checkpoint from JAX/Orbax to PyTorch BF16 before calibration.** Skip this step for inference with a released InterQuant bundle. With the virtual environment active and `env.sh` sourced, run the following once in a fresh model directory using the Google Cloud CLI and curl:

```bash
JAX_DIR="$PI05_MODEL_ROOT/jax/pi05_libero"
mkdir -p "$JAX_DIR"
gcloud storage rsync --recursive gs://openpi-assets/checkpoints/pi05_libero/ "$JAX_DIR"
```

If you already downloaded the checkpoint, set `JAX_DIR` to the absolute path of the `pi05_libero` directory containing `params/` and `assets/`. Run the [OpenPI converter](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/convert_jax_model_to_pytorch.py), copy the LIBERO normalization statistics and download the tokenizer:

```bash
(
  set -eu
  python "$OPENPI_SRC/examples/convert_jax_model_to_pytorch.py" \
    --checkpoint-dir "$JAX_DIR" --config-name pi05_libero --precision bfloat16 \
    --output-path "$PI05_MODEL_ROOT/original"
  STATS=assets/physical-intelligence/libero/norm_stats.json
  install -Dm644 "$JAX_DIR/$STATS" "$PI05_MODEL_ROOT/original/$STATS"
  mkdir -p "$OPENPI_DATA_HOME/big_vision"
  curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
    -o "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
)
```

### Calibrate and export

Calibration loads `$PI05_MODEL_ROOT/original/model.safetensors`. [Prepare the LIBERO demonstrations](docs/INSTALL.md#prepare-the-calibration-data) before running the commands below.

InterQuant uses LiftQuant's weight representation and two-stage optimizer. The vision encoder (V) reconstructs block outputs with MSE. The language backbone (L) matches hidden states, keys and values on valid tokens with equal weights on the three normalized errors. The action expert (E) averages the two normalized block-output errors under the original and quantized language prefixes. Keys and values remain in floating point.

```bash
BITS=2
BUNDLE="$PI05_MODEL_ROOT/bundles/VLE_${BITS}bit"
python -m interquant calibrate --bits "$BITS"
python -m interquant build --bits "$BITS" --out "$BUNDLE"
```

The sampler selects 320 observations from LIBERO training demonstrations: two demonstrations per task and four frames per demonstration. Each calibration stage runs for two epochs. A vision or language block receives 640 updates per stage; an expert block receives 6,400 because it sees all ten denoising steps. The five extra expert projections group inputs into batches of up to 256 rows. The calibration tasks overlap with the evaluation tasks.

`calibrate` captures the unquantized policy, checks block replay and fits the vision and language blocks. It then collects prefixes with all 18 language blocks quantized and the original vision encoder, fits the expert blocks and finishes the five extra projections. See [calibration details](docs/INSTALL.md#individual-calibration-stages) for the release protocol and module-specific runs. Complete [4-bit setup](docs/INSTALL.md#4-bit-calibration) before selecting `BITS=4`.

### Evaluate the exported bundle

For VLE, the same build writes two standalone directories. `$BUNDLE` contains the weights for the paper's floating-point reconstruction runs. `${BUNDLE}-sm89` contains the same quantized policy in the layout used by the Hugging Face releases. Each directory includes its own tokenizer and normalization statistics.

```bash
python -m interquant evaluate --bundle "$BUNDLE" --suite libero_spatial --tasks 1 --trials 1 \
  --calib-check --out "$PI05_MODEL_ROOT/results/vle-smoke"
```

To run the [compiled SM89 benchmark](docs/EVALUATION.md#packed-fused-inference), set `BUNDLE="${BUNDLE}-sm89"` after building. The [evaluation guide](docs/EVALUATION.md) also covers the unquantized baseline, complete 2,000-episode runs, validation and task-level bootstrap intervals.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`interquant/calibration/`](interquant/calibration/) | Observation sampling, teacher capture, LiftQuant optimization, H/K/V supervision and dual-prefix calibration |
| [`interquant/bundle.py`](interquant/bundle.py) | Export and load standalone policies |
| [`interquant/inference/`](interquant/inference/) | Triton projections, SM89 kernels and compiled sampling |
| [`interquant/evaluation/`](interquant/evaluation/) | LIBERO rollouts, validation and task-level bootstrap intervals |
| [`reference/`](reference/) | Archived outcomes and success rates for the paper's module combinations |

## License and dependencies

The [Apache License 2.0](LICENSE) covers the original InterQuant code in this repository. The evaluator adapts the [OpenPI LIBERO example](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py) for local inference and per-episode reporting. The [pinned dependencies](docs/INSTALL.md), data, checkpoints and tokenizer retain their own terms, including the [Gemma terms](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE_GEMMA.txt) where applicable. Obtain these materials from their respective providers. No third-party checkouts or model weights are bundled here.
