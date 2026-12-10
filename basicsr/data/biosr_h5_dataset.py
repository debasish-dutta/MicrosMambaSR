"""BioSR dataset with HDF5 training/validation and image-folder testing.

The historical class name ``BioSRH5Dataset`` is retained so existing BasicSR
YAML files continue to work. A phase may now contain:

* one or more ``.h5``/``.hdf5`` files; or
* one or more BioSR test class directories containing ``test_wf`` and
  ``test_gt`` folders; or
* explicit ``dataroot_lq`` and ``dataroot_gt`` directories.

Training samples receive a paired random crop and optional geometric
augmentation. Validation and testing preserve the complete paired images.
"""

from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import h5py
import numpy as np
import torch
from torch.utils import data as data

from basicsr.utils.registry import DATASET_REGISTRY


IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
}
H5_EXTENSIONS = {".h5", ".hdf5"}


def prctile_norm(x, min_prc=0, max_prc=100):
    """Percentile-normalize a microscopy image into [0, 1]."""
    x = np.asarray(x, dtype=np.float32)
    low = np.percentile(x, min_prc)
    high = np.percentile(x, max_prc)
    y = (x - low) / (high - low + 1e-7)
    return np.clip(y, 0, 1).astype(np.float32)


def modcrop(img, scale):
    """Crop the last two dimensions so they are divisible by ``scale``."""
    h, w = img.shape[-2:]
    h = h - h % scale
    w = w - w % scale
    return img[..., :h, :w]


def bicubic_downsample(gt, scale):
    """Create a bicubic LQ image from a two-dimensional GT image."""
    h, w = gt.shape[-2:]
    lq_h, lq_w = h // scale, w // scale
    return cv2.resize(
        gt,
        (lq_w, lq_h),
        interpolation=cv2.INTER_CUBIC,
    )


def _as_path_list(
    value: Optional[Union[str, Path, Sequence[Union[str, Path]]]],
) -> List[Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(item) for item in value]


def _read_microscopy_image(path: Path) -> np.ndarray:
    """Read an 8/16/32-bit microscopy image without changing its depth."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read microscopy image: {path}")

    image = np.asarray(image)
    image = np.squeeze(image)

    if image.ndim == 3:
        # OpenCV returns colour images as HWC. BioSR is normally grayscale,
        # but averaging keeps this loader robust to exported RGB previews.
        if image.shape[-1] in (3, 4):
            image = image[..., :3].mean(axis=-1)
        else:
            # A leading frame/channel axis can occur in TIFF-like arrays.
            image = image.mean(axis=0)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2-D microscopy image after squeezing, got "
            f"shape={image.shape} from {path}."
        )

    return image.astype(np.float32, copy=False)


def _list_images(directory: Path, recursive=True) -> List[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(f"Image directory not found: {directory}")

    iterator = directory.rglob("*") if recursive else directory.glob("*")
    files = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda path: str(path).lower())


def _pair_key(path: Path) -> str:
    """Normalize common WF/GT filename markers for safe pair matching."""
    key = path.stem.lower()
    key = re.sub(
        r"(^|[_\-.])(wf|widefield|lq|lr|input|gt|hr|target)(?=$|[_\-.])",
        r"\1",
        key,
    )
    key = re.sub(r"[_\-.]+", "_", key).strip("_")
    return key


def _unique_key_map(files: Sequence[Path], label: str) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    duplicates: Dict[str, List[Path]] = {}

    for path in files:
        key = _pair_key(path)
        if key in mapping:
            duplicates.setdefault(key, [mapping[key]]).append(path)
        else:
            mapping[key] = path

    if duplicates:
        examples = "; ".join(
            f"{key}: {[item.name for item in paths]}"
            for key, paths in list(duplicates.items())[:5]
        )
        raise ValueError(
            f"Ambiguous normalized {label} filenames. {examples}"
        )

    return mapping


def _relative_pair_key(path: Path, root: Path) -> str:
    """Return a normalized pairing key while preserving subdirectories.

    BioSR may store degradation levels below ``test_wf`` and ``test_gt``.
    Keeping the relative parent path lets ``level_01/001.tif`` match the
    corresponding level-specific GT before falling back to a shared
    ``test_gt/001.tif`` image.
    """
    relative = path.relative_to(root)
    parent_parts = [
        part.lower()
        for part in relative.parent.parts
        if part not in {"", "."}
    ]
    return "/".join([*parent_parts, _pair_key(path)])


def _pair_image_directories(
    lq_dir: Path,
    gt_dir: Path,
    recursive=True,
    allow_order_pairing=False,
) -> List[Tuple[Path, Path]]:
    lq_files = _list_images(lq_dir, recursive=recursive)
    gt_files = _list_images(gt_dir, recursive=recursive)

    if not lq_files:
        raise RuntimeError(f"No supported LQ/WF images found in: {lq_dir}")
    if not gt_files:
        raise RuntimeError(f"No supported GT images found in: {gt_dir}")

    # Two layouts occur in BioSR test data:
    #
    # 1. level-specific GT:
    #    test_wf/level_01/001.tif -> test_gt/level_01/001.tif
    # 2. one shared GT for several degradation levels:
    #    test_wf/level_01/001.tif -> test_gt/001.tif
    #    test_wf/level_02/001.tif -> test_gt/001.tif
    #
    # Therefore pairing is not necessarily one-to-one.  Prefer an exact
    # relative-path match, then use a basename match only when it identifies
    # exactly one GT image.
    gt_by_relative: Dict[str, Path] = {}
    gt_by_basename: Dict[str, List[Path]] = {}
    duplicate_relative: Dict[str, List[Path]] = {}

    for gt_path in gt_files:
        relative_key = _relative_pair_key(gt_path, gt_dir)
        if relative_key in gt_by_relative:
            duplicate_relative.setdefault(
                relative_key,
                [gt_by_relative[relative_key]],
            ).append(gt_path)
        else:
            gt_by_relative[relative_key] = gt_path

        gt_by_basename.setdefault(_pair_key(gt_path), []).append(gt_path)

    if duplicate_relative:
        examples = "; ".join(
            f"{key}: {[str(item) for item in paths]}"
            for key, paths in list(duplicate_relative.items())[:5]
        )
        raise ValueError(f"Ambiguous relative GT paths. {examples}")

    pairs: List[Tuple[Path, Path]] = []
    used_gt = set()
    unmatched_lq: List[Path] = []
    ambiguous_lq: List[Tuple[Path, List[Path]]] = []

    for lq_path in lq_files:
        gt_path = gt_by_relative.get(
            _relative_pair_key(lq_path, lq_dir)
        )
        if gt_path is None:
            candidates = gt_by_basename.get(_pair_key(lq_path), [])
            if len(candidates) == 1:
                gt_path = candidates[0]
            elif len(candidates) > 1:
                ambiguous_lq.append((lq_path, candidates))

        if gt_path is None:
            unmatched_lq.append(lq_path)
            continue

        pairs.append((lq_path, gt_path))
        used_gt.add(gt_path)

    unmatched_gt = [path for path in gt_files if path not in used_gt]

    if ambiguous_lq:
        examples = "; ".join(
            f"{lq_path}: {[str(item) for item in candidates]}"
            for lq_path, candidates in ambiguous_lq[:5]
        )
        raise ValueError(
            "Ambiguous WF/GT test pairing after relative-path matching. "
            f"ambiguous_lq={len(ambiguous_lq)}. Examples: {examples}"
        )

    if unmatched_lq or unmatched_gt:
        if allow_order_pairing and len(lq_files) == len(gt_files):
            return list(zip(lq_files, gt_files))

        raise ValueError(
            "Could not establish a complete WF/GT test pairing. "
            f"unmatched_lq={len(unmatched_lq)}, "
            f"unmatched_gt={len(unmatched_gt)}. "
            "Use matching relative paths or unique matching stems "
            "(optionally with _wf/_gt markers). Set allow_order_pairing: "
            "true only when WF and GT counts are equal and sorted order has "
            "been verified."
        )

    return pairs


def _infer_test_pair_dirs(root: Path) -> Tuple[Path, Path]:
    """Infer BioSR's ``test_wf`` and ``test_gt`` directories."""
    if root.name.lower() in {"test", "test_wf", "test_gt"}:
        base = root.parent
    else:
        base = root

    candidates = [
        (base / "test_wf", base / "test_gt"),
        (base / "wf", base / "gt"),
        (base / "lq", base / "gt"),
        (base / "lr", base / "hr"),
    ]

    for lq_dir, gt_dir in candidates:
        if lq_dir.is_dir() and gt_dir.is_dir():
            return lq_dir, gt_dir

    raise FileNotFoundError(
        f"Could not infer paired test folders below {base}. Expected "
        "test_wf/test_gt (preferred), wf/gt, lq/gt, or lr/hr."
    )


def _paired_random_crop(
    gt: np.ndarray,
    lq: np.ndarray,
    gt_size: int,
    scale: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop aligned GT/LQ NumPy arrays using the configured SR scale."""
    if gt_size <= 0:
        raise ValueError(f"gt_size must be positive, got {gt_size}.")
    if gt_size % scale != 0:
        raise ValueError(
            f"gt_size={gt_size} must be divisible by scale={scale}."
        )

    lq_size = gt_size // scale
    gt_h, gt_w = gt.shape[-2:]
    lq_h, lq_w = lq.shape[-2:]

    usable_lq_h = min(lq_h, gt_h // scale)
    usable_lq_w = min(lq_w, gt_w // scale)

    if usable_lq_h < lq_size or usable_lq_w < lq_size:
        raise ValueError(
            "BioSR pair is smaller than the requested training crop: "
            f"LQ={lq.shape}, GT={gt.shape}, gt_size={gt_size}, scale={scale}."
        )

    top = random.randint(0, usable_lq_h - lq_size)
    left = random.randint(0, usable_lq_w - lq_size)

    lq = lq[top : top + lq_size, left : left + lq_size]
    gt_top = top * scale
    gt_left = left * scale
    gt = gt[
        gt_top : gt_top + gt_size,
        gt_left : gt_left + gt_size,
    ]

    return gt, lq


def _augment_pair(
    gt: np.ndarray,
    lq: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply identical random flips and 90-degree rotation to a pair."""
    if random.random() < 0.5:
        gt = np.flip(gt, axis=1)
        lq = np.flip(lq, axis=1)
    if random.random() < 0.5:
        gt = np.flip(gt, axis=0)
        lq = np.flip(lq, axis=0)
    if random.random() < 0.5:
        gt = np.rot90(gt)
        lq = np.rot90(lq)

    return np.ascontiguousarray(gt), np.ascontiguousarray(lq)


@DATASET_REGISTRY.register()
class BioSRH5Dataset(data.Dataset):
    """Mixed HDF5/image-folder BioSR paired dataset."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.phase = str(opt.get("phase", "train")).lower()
        self.input_key = opt.get("input_key", "wf")
        self.gt_key = opt.get("gt_key", "gt")
        self.norm = opt.get("norm", "percentile")
        self.use_raw_as_wf = bool(opt.get("use_raw_as_wf", False))
        self.synthetic_lq_from_gt = bool(
            opt.get("synthetic_lq_from_gt", False)
        )
        self.resize_gt_to_scale = bool(
            opt.get("resize_gt_to_scale", False)
        )
        if self.resize_gt_to_scale and self.phase == "train":
            raise ValueError(
                "resize_gt_to_scale is an evaluation-only BioSR option; "
                "it must not be enabled for training."
            )
        self.scale = int(opt.get("scale", 2))
        self.gt_size = int(opt.get("gt_size", 128))
        self.use_augment = bool(opt.get("use_augment", True))
        self.recursive = bool(opt.get("recursive", True))
        self.allow_order_pairing = bool(
            opt.get("allow_order_pairing", False)
        )

        self.h5_paths: List[Path] = []
        self.files: List[Optional[h5py.File]] = []
        self.records: List[Tuple] = []

        explicit_lq = opt.get("dataroot_lq", opt.get("dataroot_wf"))
        explicit_gt = opt.get("dataroot_gt")

        if (explicit_lq is None) != (explicit_gt is None):
            raise ValueError(
                "dataroot_lq/dataroot_wf and dataroot_gt must be provided "
                "together."
            )

        if explicit_lq is not None:
            lq_roots = _as_path_list(explicit_lq)
            gt_roots = _as_path_list(explicit_gt)
            if len(lq_roots) != len(gt_roots):
                raise ValueError(
                    "dataroot_lq and dataroot_gt must contain the same "
                    "number of directories."
                )
            for lq_dir, gt_dir in zip(lq_roots, gt_roots):
                self._add_image_pairs(lq_dir, gt_dir, lq_dir.parent.name)
        else:
            source_value = opt.get(
                "dataroot_h5",
                opt.get("dataroot", opt.get("dataroot_images")),
            )
            sources = _as_path_list(source_value)
            if not sources:
                raise KeyError(
                    "BioSRH5Dataset requires dataroot_h5, dataroot, "
                    "dataroot_images, or paired dataroot_lq/dataroot_gt."
                )

            for source in sources:
                if source.suffix.lower() in H5_EXTENSIONS:
                    self._add_h5_source(source)
                elif source.is_dir():
                    lq_dir, gt_dir = _infer_test_pair_dirs(source)
                    self._add_image_pairs(
                        lq_dir,
                        gt_dir,
                        lq_dir.parent.name,
                    )
                else:
                    raise FileNotFoundError(
                        f"BioSR source is neither an HDF5 file nor a "
                        f"test class directory: {source}"
                    )

        max_samples = opt.get("max_samples")
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples > 0:
                self.records = self.records[:max_samples]

        if not self.records:
            raise RuntimeError("BioSR dataset contains no usable samples.")

    def _add_h5_source(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"BioSR HDF5 file not found: {path}")

        file_idx = len(self.h5_paths)
        self.h5_paths.append(path)
        self.files.append(None)

        with h5py.File(path, "r") as h5:
            count_key = (
                self.gt_key
                if self.synthetic_lq_from_gt
                else self.input_key
            )
            if count_key not in h5:
                raise KeyError(
                    f"Dataset key {count_key!r} not found in {path}. "
                    f"Available keys: {list(h5.keys())}"
                )
            if self.gt_key not in h5:
                raise KeyError(
                    f"GT key {self.gt_key!r} not found in {path}."
                )
            n = int(h5[count_key].shape[0])

        for local_idx in range(n):
            self.records.append(("h5", file_idx, local_idx))

    def _add_image_pairs(
        self,
        lq_dir: Path,
        gt_dir: Path,
        dataset_name: str,
    ) -> None:
        pairs = _pair_image_directories(
            lq_dir,
            gt_dir,
            recursive=self.recursive,
            allow_order_pairing=self.allow_order_pairing,
        )

        # Synthetic scale-specific evaluation uses the GT as its source and
        # must include each GT only once.  BioSR's folder test set may contain
        # several WF degradation levels that all share the same GT; retaining
        # every WF entry here would duplicate an identical synthetic sample.
        if self.synthetic_lq_from_gt:
            unique_pairs = []
            seen_gt = set()
            for lq_path, gt_path in pairs:
                gt_key = str(gt_path.resolve())
                if gt_key in seen_gt:
                    continue
                seen_gt.add(gt_key)
                unique_pairs.append((lq_path, gt_path))
            pairs = unique_pairs

        for lq_path, gt_path in pairs:
            self.records.append(
                ("image", lq_path, gt_path, dataset_name)
            )

    def _get_file(self, file_idx):
        if self.files[file_idx] is None:
            self.files[file_idx] = h5py.File(
                self.h5_paths[file_idx],
                "r",
            )
        return self.files[file_idx]

    def _load_h5(self, file_idx, local_idx):
        h5 = self._get_file(file_idx)
        gt = h5[self.gt_key][local_idx].astype(np.float32)

        if self.synthetic_lq_from_gt:
            # LQ generation is centralized in __getitem__ so HDF5 and plain
            # image sources follow exactly the same scale-specific protocol.
            lq = gt
        else:
            lq = h5[self.input_key][local_idx].astype(np.float32)

        source = self.h5_paths[file_idx]
        path_label = f"{source}:{local_idx}"
        return lq, gt, path_label, path_label, source.stem

    @staticmethod
    def _load_image_pair(record):
        _, lq_path, gt_path, dataset_name = record
        lq = _read_microscopy_image(lq_path)
        gt = _read_microscopy_image(gt_path)
        return lq, gt, str(lq_path), str(gt_path), dataset_name

    @staticmethod
    def _collapse_to_2d(image, use_raw_as_wf=False):
        image = np.asarray(image, dtype=np.float32)
        image = np.squeeze(image)

        if image.ndim == 3:
            # Raw SIM stacks are frame-first in the converted HDF5 files.
            if use_raw_as_wf:
                image = image.mean(axis=0)
            elif image.shape[0] == 1:
                image = image[0]
            elif image.shape[-1] == 1:
                image = image[..., 0]
            else:
                raise ValueError(
                    "Received a 3-D BioSR sample. Set use_raw_as_wf: true "
                    f"to average raw frames. Shape: {image.shape}"
                )

        if image.ndim != 2:
            raise ValueError(
                f"BioSR samples must resolve to 2-D arrays, got {image.shape}."
            )

        return image

    def _normalize_pair(self, lq, gt):
        if self.norm == "percentile":
            return prctile_norm(lq), prctile_norm(gt)
        if self.norm == "65535":
            return (
                (lq / 65535.0).astype(np.float32),
                (gt / 65535.0).astype(np.float32),
            )
        if self.norm in (None, "none"):
            return lq.astype(np.float32), gt.astype(np.float32)
        raise ValueError(
            f"Unsupported BioSR normalization mode: {self.norm!r}."
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        if record[0] == "h5":
            _, file_idx, local_idx = record
            lq, gt, lq_path, gt_path, dataset_name = self._load_h5(
                file_idx,
                local_idx,
            )
        else:
            lq, gt, lq_path, gt_path, dataset_name = self._load_image_pair(
                record
            )

        lq = self._collapse_to_2d(lq, self.use_raw_as_wf)
        gt = self._collapse_to_2d(gt, False)

        if self.synthetic_lq_from_gt:
            gt = modcrop(gt, self.scale)
            lq = bicubic_downsample(gt, self.scale)
        else:
            expected_gt_shape = (
                lq.shape[-2] * self.scale,
                lq.shape[-1] * self.scale,
            )
            if gt.shape[-2:] != expected_gt_shape:
                if self.resize_gt_to_scale:
                    interpolation = (
                        cv2.INTER_AREA
                        if (
                            gt.shape[-2] > expected_gt_shape[0]
                            or gt.shape[-1] > expected_gt_shape[1]
                        )
                        else cv2.INTER_CUBIC
                    )
                    gt = cv2.resize(
                        gt,
                        (expected_gt_shape[1], expected_gt_shape[0]),
                        interpolation=interpolation,
                    ).astype(np.float32, copy=False)
                else:
                    native_scale_h = gt.shape[-2] / lq.shape[-2]
                    native_scale_w = gt.shape[-1] / lq.shape[-1]
                    raise ValueError(
                        "BioSR LQ/GT scale mismatch before cropping or "
                        f"metrics: LQ={lq.shape[-2:]}, GT={gt.shape[-2:]}, "
                        f"configured_scale={self.scale}, "
                        f"native_scale=({native_scale_h:.4g}, "
                        f"{native_scale_w:.4g}), lq_path={lq_path}, "
                        f"gt_path={gt_path}. For an explicitly resampled "
                        "evaluation target, set resize_gt_to_scale: true "
                        "only in the val/test dataset. For synthetic x2/x4 "
                        "benchmarking, set synthetic_lq_from_gt: true. To "
                        "evaluate native WF images without resampling GT, "
                        "use a model whose upscale equals the native BioSR "
                        "scale."
                    )

        lq, gt = self._normalize_pair(lq, gt)

        if self.phase == "train":
            gt, lq = _paired_random_crop(
                gt,
                lq,
                self.gt_size,
                self.scale,
            )
            if self.use_augment:
                gt, lq = _augment_pair(gt, lq)

        # CHW tensors expected by BasicSR.
        lq = np.ascontiguousarray(lq[None, :, :])
        gt = np.ascontiguousarray(gt[None, :, :])

        return {
            "lq": torch.from_numpy(lq).float(),
            "gt": torch.from_numpy(gt).float(),
            "lq_path": lq_path,
            "gt_path": gt_path,
            "dataset_name": dataset_name,
        }

    def __getstate__(self):
        """Drop open HDF5 handles when DataLoader workers are spawned."""
        state = self.__dict__.copy()
        state["files"] = [None] * len(self.h5_paths)
        return state

    def __del__(self):
        for handle in getattr(self, "files", []):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
