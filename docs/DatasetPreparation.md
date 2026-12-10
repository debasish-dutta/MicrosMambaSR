# Dataset Preparation

This guide describes the data layout for reproducing MicrosMambaSR on SR-CACO-2 and BioSR. Run the commands from the repository root, after installing the project. The datasets are downloaded separately; keep local images and generated HDF5 files out of Git. Follow the terms of the original dataset releases.

## 1. SR-CACO-2: paired confocal microscopy

Download the **paired patch archive** from the [official SR-CACO-2 release](https://github.com/sbelharbi/sr-caco-2). Use the patch archive rather than the full-tile archive. Keep the original TIFF filenames and place the existing `hr_div_*` folders directly under the configured `data_root`:

```text
datasets/
  Caco2/
    hr_div_1/     # Reference HR patches
    hr_div_2/     # Acquired LR patches for ×2
    hr_div_4/     # Acquired LR patches for ×4
  srcaco2_folds/  # Exact LR/HR split manifests used for the paper
```

If the archive extracts as `caco2/caco2/hr_div_1`, set `data_root` to the inner directory or move the patch folders into the layout above. Do not regenerate the ×2 or ×4 inputs from HR; the paper uses the paired LR images. Keep the two roots separate: `data_root` points to the image folders, and `splits_root` points to the fold manifests.

Copy the original `datasets/srcaco2_folds/` manifests from the experiment checkout, or use the same manifests supplied with the release. Keep the train/validation/test assignments, marker IDs (`CELL0`, `CELL1`, `CELL2`), and LR/HR pair order unchanged. If manifest entries contain paths from another machine, adjust only the path prefix, not the sample identities. Do not create a new random patch split to reproduce the paper.

In the released SR-CACO-2 YAML, check these fields in each dataset stanza:

```yaml
type: Caco2Dataset
data_root: datasets/Caco2
splits_root: datasets/srcaco2_folds
cell: all
out_size: 512
```

The paper configuration evaluates 4,413 pairs per scale (1,471 per marker). At evaluation, the expected model-input/target sizes are `256×256 → 512×512` for ×2 and `128×128 → 512×512` for ×4. These are the evaluation sizes, not instructions to resize the TIFFs on disk. Leave the crop and resizing settings in the released YAML unchanged.

## 2. BioSR: wide-field inputs and SIM references

Obtain BioSR from the [original dataset release on Figshare](https://figshare.com/articles/dataset/BioSR/13264793). The loader uses prepared paired images: wide-field (`WF`) inputs and structured illumination microscopy (`SIM`) references (`GT`). The folder names below describe the **prepared export**, not necessarily the layout of the downloaded archive.

```text
datasets/BioSR/
  CCPs_train.h5
  CCPs_val.h5
  ER_train.h5
  ER_val.h5
  F-actin_train.h5
  F-actin_val.h5
  Microtubules_train.h5
  Microtubules_val.h5
  test/
    CCPs/                # Each structure contains test_wf/ and test_gt/
    ER/
    F-actin/
    F-actin_Nonlinear/
    Microtubules/
```

### Pack the training and validation pairs

Use the same prepared TIFF exports and split assignments as the paper. The HDF5 conversion step **packages existing pairs**; it does not generate WF/GT images, crop the original acquisitions, or create a train/validation split. The converter expects each structure directory to contain `training_wf/`, `training_gt/`, `validate_wf/`, and `validate_gt/` (it also accepts `validation_wf/` and `validation_gt/`). If you only have the raw archive, obtain the paper's prepared export or reproduce that export with its exact preprocessing and original split assignments before running the converter.

If the prepared HDF5 files are already available, copy them into `datasets/BioSR/`. Otherwise, use the paper's `convert_all_biosr_to_h5.py` with the command below. Set `BIOSR_CONVERTER` to the actual location of that utility (for example, a local copy or `docs/convert_all_biosr_to_h5.py` if bundled with the release). No top-level `scripts/` directory is required.

```bash
BIOSR_CONVERTER=/path/to/convert_all_biosr_to_h5.py
BIOSR_PREPARED=/path/to/prepared/BioSR

python "$BIOSR_CONVERTER" \
  --train-root "$BIOSR_PREPARED/train" \
  --test-root "$BIOSR_PREPARED/test" \
  --out datasets/BioSR \
  --cell-types CCPs ER F-actin Microtubules \
  --splits train val \
  --no-raw
```

The converter needs `h5py`, `numpy`, `tifffile`, and `tqdm`. Each HDF5 file stores paired `wf` and `gt` arrays shaped `[N, H, W]` at their respective resolutions; row `i` must refer to the same field in both arrays. The converter also records `sample_id`. Raw SIM frames are not needed for this WF-to-SIM model. The converter writes `uint16`; use the paper's original prepared images and do not convert to 8-bit PNG or renormalize them during export.

Point each train/validation stanza at its own HDF5 file list using `dataroot_h5`. The native ×2 run uses CCPs, ER, F-actin and Microtubules. Leave out `F-actin_Nonlinear` from native ×2 train/validation: its native training pairs are `128×128 → 384×384` (×3), not `128×128 → 256×256`. Do not enable `resize_gt_to_scale` in training.

### Keep the ×2 and ×4 test protocols separate

Copy the prepared test folders under `datasets/BioSR/test/`, keeping each structure's `test_wf/`, `test_gt/` and nested signal-level directories as exported. Point each test stanza's `dataroot` to the **structure directory**, for example `datasets/BioSR/test/CCPs`. Keep recursive traversal enabled and order-based fallback pairing disabled. Do not flatten signal-level folders: multiple WF images may legitimately reference one GT image.

| Setting | BioSR ×2 | BioSR ×4 |
| --- | --- | --- |
| Input | Acquired WF images at the exported signal levels | Bicubic downsampling of the SIM target |
| `synthetic_lq_from_gt` | `false` | `true` |
| `resize_gt_to_scale` | `true`, for shape mismatches during testing | `false` |
| Expected number of evaluated pairs | 5,400 across the four training-domain structures; 6,750 if the nonlinear subset is included | 1,500 under the paper's synthetic test protocol |

For ×2 testing with `F-actin_Nonlinear`, the native `768×768` reference is downsampled to `512×512` to match the model output from a `256×256` WF input. This is a separate, target-resampled evaluation on a subset absent from ×2 training; it is not native ×3 SR. For ×4, the loader crops the GT dimensions to multiples of four before downsampling and uses each GT file path once, even when several WF levels point to it. Keep the test folders rather than repacking ×4 into HDF5: repeated GT rows can otherwise change the evaluated sample count. Compare methods within each protocol; the ×2 and ×4 scores are not a controlled comparison of scale alone.

## 3. Run and verify

Use the final resolved YAMLs distributed in `options/train/` and `options/test/`. Run them directly, for example (use the matching filenames from the release):

```bash
python basicsr/train.py -opt options/train/MicrosMambaSR_CACO2_x2.yml
python basicsr/test.py -opt options/test/test_MicrosMambaSR_CACO2_x2.yml
python basicsr/test.py -opt options/test/test_MicrosMambaSR_BioSR_x2.yml
```

- Check the resolved paths, scale, and checkpoint in the startup log. Use the checkpoint specified for that dataset, scale, and training objective.
- Check that SR and GT dimensions match before computing metrics. Compare loader counts against the expected test split rather than the number of files in the raw archive.
- For BioSR, separate test loaders give per-structure results. To reproduce an image-weighted overall score, weight structure means by their evaluated pair counts. An equal-weight structure mean is a different statistic.
- If reproducing centre-ROI or per-marker numbers, use the evaluation entry point and settings specified for that table. A standard full-image `basicsr/test.py` run is not a substitute for the ROI protocol.
