# Install InterQuant

Use Linux x86-64 with Bash, Git, Python 3.11 (`venv` and development headers), a C compiler, and an NVIDIA GPU and driver supporting CUDA 12.8. PyTorch supplies its own CUDA runtime. LIBERO evaluation needs system OpenGL and EGL libraries and the NVIDIA EGL driver. Use Ampere or newer for packed inference.

From the InterQuant directory:

```bash
bash setup.sh
source .venv/bin/activate
source env.sh
```

`setup.sh` creates the repository-local `.venv`, installs PyTorch 2.8.0 and torchvision 0.23.0 CUDA 12.8 wheels, and installs `requirements.txt`. It overlays OpenPI's `transformers_replace` files on Transformers 4.53.2 **inside this `.venv`**. Rerun `bash setup.sh` if you reinstall Transformers. OpenPI uses CPU JAX; the policy and calibration run on CUDA.

The script fetches these checkouts into `third_party/`:

| Directory | Source | Commit |
| --- | --- | --- |
| `openpi` | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) | `215abfb217dbac7d5f1273282331b9b1866c0479` |
| `libero` | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c` (OpenPI's LIBERO submodule revision) |
| `LiftQuant` | [Heliulu/LiftQuant](https://github.com/Heliulu/LiftQuant) | `72b3875c770e4579639931fed89dc95e4067edac` |

`env.sh` adds InterQuant, OpenPI, its bundled client, LIBERO and LiftQuant to `PYTHONPATH`. You can then run `python -m interquant` from any directory. It sets the tokenizer cache and creates LIBERO's local configuration. If you move the working files, recreate `libero_config/config.yaml` by moving the old file aside and sourcing `env.sh` again. The full teacher capture alone takes about 36 GiB. Allow additional disk space for the training data, checkpoints, calibrated blocks and each exported model.

For [released model inference](../README.md#run-a-released-policy), stop here. The SM89 kernels compile with `libnvrtc.so.12` from the PyTorch CUDA dependencies. Run on a device with compute capability 8.9 and set the correct EGL device on multi-GPU hosts. The following sections prepare a new calibration run.

## Prepare the original policy

Follow the [download and conversion commands](../README.md#openpi-checkpoint) for the public `pi05_libero` checkpoint from [OpenPI’s LIBERO benchmark](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md#results). Keep `pi05` in the input directory name: the [pinned converter](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/convert_jax_model_to_pytorch.py) uses the path to select the expert architecture.

InterQuant expects `original/model.safetensors` (PyTorch BF16) and `original/assets/physical-intelligence/libero/norm_stats.json` under `PI05_MODEL_ROOT`. Copy the statistics from the checkpoint itself: the converter looks for `assets/` in its parent directory. The converter initializes the unused expert vocabulary head randomly. Action inference calls the expert backbone and `action_out_proj` directly.

## Prepare the calibration data

Download the [LeRobot-format LIBERO training split](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f). The pinned revision provides per-episode Parquet files with both camera images. If you already have this revision, set `LIBERO_DATA` to its root and skip the download.

```bash
hf download physical-intelligence/libero --repo-type dataset \
  --revision a4336d589d589045d1c56423ffdf3b88a0e19b1f \
  --include 'meta/*' 'data/*' --local-dir "$PI05_MODEL_ROOT/libero"
python -m interquant prepare
```

The sampler writes 320 observations to `calibration/calib_320.npz` under `PI05_MODEL_ROOT`. Continue with [calibration and export](../README.md#calibrate-and-export).

## Individual calibration stages

The released weights and [reference results](../reference/libero.csv) use the third, masked vision-tower call for vision calibration (`masked_placeholder`). This selection applies only to the vision reconstruction loss. Policy inference and language-prefix capture use the standard OpenPI inputs. Completed blocks are reused. Use a fresh `PI05_MODEL_ROOT` if the checkpoint, dataset or capture protocol changes. Transform initialization can vary across runs.

`python -m interquant calibrate --bits 2` runs `capture`, `capture-root`, `check`, `vision`, `language`, `prefix`, `expert` and `projections` in that order. Use `python -m interquant calibrate --help` to select a stage. For example, after capture, `python -m interquant calibrate language --bits 2 --blocks 0` fits only the first language block.

To resume, repeat the same command. InterQuant checks the replay report and all 18 prefix files before loading a model. It recaptures only observations with missing or incomplete root projections, preserving valid projections. If a saved projection fails validation, use `calibrate projections --bits 2 --linears NAME --force` to replace that projection.

Prefix and expert block `i` record a SHA-256 digest of the packed language weights from block 0 through `i`. Copying the files without preserving timestamps is fine. Keep the matching language blocks even for an expert-only build. If you change language block `i`, move the affected `E_b*` files from `i` onward aside for that bit width, then rerun `python -m interquant calibrate --bits 2` (substitute your bit width). It regenerates missing or stale prefixes and fits the missing expert blocks.

For older calibration directories without these digests, keep a backup, move all expert blocks for that bit width aside, and run the same command. InterQuant refreshes unverified prefixes and replay reports. Previously exported bundles can still be used directly.

`vision` and `projections` accept `--epochs1 0` or `--epochs2 0` to skip a stage in a short run. Resume with the same settings. Export requires two epochs per stage.

For `vision`, `language` and `expert`, `--blocks` selects distinct, zero-based indices in the order given. `--shard RANK/TOTAL` then takes every `TOTAL`-th entry starting at `RANK`. For example, `--blocks 1 3 5 7 --shard 0/2` selects blocks 1 and 5. The rank must start at zero and be less than the number of shards. Each shard must have at least one block.

To build a language-only policy, run `python -m interquant calibrate capture` once, then `python -m interquant calibrate language --bits 2` and `python -m interquant build --modules L --bits 2 --out work/bundles/L_2bit`. Expert calibration always uses both prefixes, even for an expert-only export.

`build` publishes directories with Linux `renameat2(RENAME_NOREPLACE)` to protect existing outputs. If the destination filesystem lacks support, choose a new `--out` path on a supported local filesystem such as ext4. Wait for both bundles before writing to either directory. If the second publication fails, rollback preserves files added, replaced or edited in the first directory. If another process takes the original path during recovery, the error reports where to find the preserved files.

## 4-bit calibration

The pinned LiftQuant checkout supplies the `16to8`, `20to8`, and `24to8` projection matrices. It does not supply `16to4.pt`. For 4-bit calibration, generate it once after installing, with the CUDA device you intend to use visible:

```bash
(
    set -eo pipefail
    cd third_party/LiftQuant
    if [ ! -e lattice/16to4.pt ]; then
        sed -e 's/^D_in = 32$/D_in = 16/' \
            -e 's/^D_out = 16$/D_out = 4/' \
            -e '/^device = /a torch.manual_seed(20261201)' lattice_generator2.py \
            | ../../.venv/bin/python -I -
    fi
)
```

This uses the upstream generator with the experiment's dimensions and seed (3,000 epochs per repeat, five repeats). It writes a `4 × 16` matrix to `third_party/LiftQuant/lattice/16to4.pt`. Use the same matrix for a repeated calibration run; regenerating it on a different device may change the values.

`setup.sh` also updates the two LiftQuant linear constructors in this isolated checkout to route the 4-output projection through the same transform-sizing branch as the 8-output projection. It verifies the pinned source and will stop rather than overwrite other edits to `tmplinear.py`. This change is required for 4-bit calibration. The pinned LiftQuant revision has no standalone license file. Its source and upstream matrices come directly from LiftQuant and are not redistributed here.
