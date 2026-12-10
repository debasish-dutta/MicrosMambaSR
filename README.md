# MicrosMambaSR

> **Release status:** This is the initial code release for manuscript submission only. It accompanies the submitted manuscript and does not indicate acceptance or publication.

MicrosMambaSR is a state-space model for single-image super-resolution of microscopy images. It combines a local feature branch with multi-scale octo-directional selective scanning to model structures at different sizes and orientations. This repository uses a modified [BasicSR](https://github.com/XPixelGroup/BasicSR) pipeline for training and evaluation on SR-CACO-2 and BioSR.

## Repository layout

```text
basicsr/              Model, datasets, metrics, and train/test entry points
options/train/        Standalone training YAMLs
options/test/         Standalone evaluation YAMLs
docs/                Dataset preparation instructions
datasets/            Local datasets and split manifests
pretrained_models/   Local destination for .pth checkpoints
```

Run all commands from the repository root. The YAMLs can be passed directly to BasicSR; no shell wrappers or config resolver are needed.

## Installation

Use Linux with an NVIDIA GPU and a CUDA-enabled PyTorch build for the released selective-scan implementation. The release environment is named `microsmambasr`; the old BasicSR environment is not required.

```bash
conda env create -f environment.yml
conda activate microsmambasr
```

1. Install the matching CUDA builds of **PyTorch and torchvision** using the [PyTorch version-specific installation instructions](https://pytorch.org/get-started/previous-versions/).
2. Install the compatible **`mamba-ssm` build with `selective_scan_cuda` support**. Match the build to the Python, PyTorch, and CUDA versions in your environment. If building from source, follow the instructions for the specific [Mamba release](https://github.com/state-spaces/mamba/releases) you are installing. A build that imports `mamba_ssm` but lacks `selective_scan_cuda` is not sufficient for this implementation.
3. Installation: Requires Linux, Conda, and a working NVIDIA driver. From the repository root:

```bash
bash install.sh && conda activate microsmambasr
python - <<'PY'
import torch
import selective_scan_cuda
import basicsr

assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("BasicSR source:", basicsr.__file__)
PY
```

The BasicSR source path should point into this checkout. The release notes should identify the exact Python, PyTorch, torchvision, CUDA, and Mamba versions used to reproduce the paper results. For installation on a managed network, use the institution's approved proxy or package mirror if pip cannot reach its index; do not disable TLS verification.

## Prepare the data

Follow [Dataset Preparation](docs/DatasetPreparation.md) for download sources, folder layouts, split manifests, and BioSR HDF5 conversion. Data are not bundled with the code. Keep the paper's split assignments and LR/GT pairing intact.

| Dataset | Scale | Evaluation inputs |
| --- | --- | --- |
| SR-CACO-2 | ×2, ×4 | Paired confocal LR patches from the corresponding acquisition scale |
| BioSR | ×2 | Acquired wide-field images; the optional F-actin-Nonlinear subset uses an explicitly resized target |
| BioSR | ×4 | Bicubically downsampled SIM targets; each test GT file contributes one synthetic pair |

The BioSR ×2 and ×4 tests differ in both input generation and sample composition. Compare methods within the same test protocol. F-actin-Nonlinear is not part of the native BioSR ×2 training set; report its target-resampled test results separately when distinguishing training-domain performance from held-out performance.

## Evaluate a checkpoint

Place the matching `.pth` file under `pretrained_models/`, or point `path.pretrain_network_g` in the test YAML to the checkpoint from your own training run. If checkpoints from multiple experiments share a filename such as `net_g_latest.pth`, give them distinct filenames and update their YAMLs accordingly. Use the checkpoint for the exact dataset, scale, and training variant; preserve `param_key_g` (for example, `params_ema` for an EMA checkpoint) and leave strict loading enabled.

The commands below use the release naming convention. If a YAML retains its experiment-specific filename, pass that filename instead.

```bash
# SR-CACO-2 ×2 and ×4
python basicsr/test.py -opt options/test/test_MicrosMambaSR_CACO2_x2.yml
python basicsr/test.py -opt options/test/test_MicrosMambaSR_CACO2_x4.yml

# BioSR ×2 and ×4
python basicsr/test.py -opt options/test/test_MicrosMambaSR_BioSR_x2.yml
python basicsr/test.py -opt options/test/test_MicrosMambaSR_BioSR_x4.yml
```

First verify the checkpoint path, input/target dimensions, and sample counts in the log. Standard `basicsr/test.py` commands report the metrics configured in the test YAML. Reproducing centre-ROI or per-marker tables requires the corresponding evaluation settings and entry point, not just a full-image test run.

## Train

Use the training YAML for the dataset and scale. For example:

```bash
python basicsr/train.py -opt options/train/MicrosMambaSR_CACO2_x2.yml
python basicsr/train.py -opt options/train/MicrosMambaSR_BioSR_x2.yml
```

For ×4, use the matching `_x4.yml` configuration; do not change only the network scale in a ×2 YAML. For paper reproduction, retain the data pipeline, crop sizes, loss settings, and training schedule in each released configuration. Test the resulting checkpoint using its matching evaluation YAML.

## Citation

If you use MicrosMambaSR in your research, please cite this software release. This entry refers to the code, not a published article.

```bibtex
@misc{dutta2026microsmambasr,
  author       = {Dutta, Debasish},
  title        = {{MicrosMambaSR}: Code for Microscopy Super-Resolution},
  year         = {2026},
  howpublished = {Software repository},
  note         = {Initial code release for manuscript submission}
}
```

## Attribution and license

This implementation builds on [BasicSR](https://github.com/XPixelGroup/BasicSR) and uses [Mamba](https://github.com/state-spaces/mamba) for selective scanning. BasicSR is distributed under Apache 2.0; see the license files in this checkout for the applicable notices. The datasets are obtained separately under their respective terms, linked in the [dataset guide](docs/DatasetPreparation.md).
