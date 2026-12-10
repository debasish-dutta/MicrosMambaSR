import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils import data as data

from basicsr.utils.registry import DATASET_REGISTRY


def read_pairs(path_file):
    pairs = {}
    path_file = Path(path_file)

    if not path_file.is_file():
        raise FileNotFoundError(f"Missing fold file: {path_file}")

    with open(path_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            id_1, id_2 = line.split(",")

            if id_1 in pairs:
                raise KeyError(f"Duplicate key in {path_file}: {id_1}")

            pairs[id_1] = id_2

    return pairs


def clean_key(key, code_identifier="__NONE__"):
    if code_identifier in [None, "", "__NONE__"]:
        return key
    return key.split(code_identifier)[0]


def imread_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(path)

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = img.astype(np.float32)

    if img.max() > 1:
        if img.max() > 255:
            img = img / 65535.0
        else:
            img = img / 255.0

    return img


def modcrop(img, scale):
    h, w = img.shape
    h = h - h % scale
    w = w - w % scale
    return img[:h, :w]


def paired_random_crop(lq, gt, gt_size, scale):
    lq_size = gt_size // scale

    h_lq, w_lq = lq.shape

    if h_lq < lq_size or w_lq < lq_size:
        raise ValueError(f"LQ too small: {lq.shape}, required {lq_size}")

    top_lq = random.randint(0, h_lq - lq_size)
    left_lq = random.randint(0, w_lq - lq_size)

    top_gt = top_lq * scale
    left_gt = left_lq * scale

    lq = lq[top_lq:top_lq + lq_size, left_lq:left_lq + lq_size]
    gt = gt[top_gt:top_gt + gt_size, left_gt:left_gt + gt_size]

    return lq, gt


def augment_pair(lq, gt):
    mode = random.randint(0, 7)

    if mode == 0:
        pass
    elif mode == 1:
        lq, gt = np.flipud(lq), np.flipud(gt)
    elif mode == 2:
        lq, gt = np.fliplr(lq), np.fliplr(gt)
    elif mode == 3:
        lq, gt = np.flipud(np.fliplr(lq)), np.flipud(np.fliplr(gt))
    elif mode == 4:
        lq, gt = np.rot90(lq), np.rot90(gt)
    elif mode == 5:
        lq, gt = np.flipud(np.rot90(lq)), np.flipud(np.rot90(gt))
    elif mode == 6:
        lq, gt = np.fliplr(np.rot90(lq)), np.fliplr(np.rot90(gt))
    elif mode == 7:
        lq, gt = np.flipud(np.fliplr(np.rot90(lq))), np.flipud(
            np.fliplr(np.rot90(gt))
        )

    return np.ascontiguousarray(lq), np.ascontiguousarray(gt)


@DATASET_REGISTRY.register()
class Caco2Dataset(data.Dataset):
    """
    BasicSR-compatible SR-CACO-2 dataset.

    YAML options:
        data_root: path to Caco-2 image root
        splits_root: path to srcaco2_folds
        scale: 2 | 4 | 8
        cell: 0 | 1 | 2 | all
        phase: train | val | test

    Auto-constructed fold names:
        caco2_train_X_2_in_256_out_512_cell_CELL0
        caco2_val_X_2_in_256_out_512_cell_CELL0
        caco2_test_X_2_in_256_out_512_cell_CELL0

    h_l.txt format:
        hr_div_1/xxx.tif,hr_div_2/xxx.tif
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt

        self.data_root = Path(opt["data_root"])
        self.ds_dir = opt.get("ds_dir", "")

        self.scale = int(opt.get("scale", 2))
        self.phase = opt.get("phase", "train")

        if self.scale not in [2, 4, 8]:
            raise ValueError(f"scale must be one of [2, 4, 8], got {self.scale}")

        cell_opt = opt.get("cell", 0)
        if str(cell_opt).lower() == "all":
            self.cells = [0, 1, 2]
        else:
            self.cells = [int(cell_opt)]

        for c in self.cells:
            if c not in [0, 1, 2]:
                raise ValueError(f"cell must be one of [0, 1, 2, 'all'], got {cell_opt}")

        if self.scale == 8:
            self.img_size = 64
        elif self.scale == 4:
            self.img_size = 128
        else:
            self.img_size = 256

        self.out_size = int(opt.get("out_size", 512))
        self.gt_size = int(opt.get("gt_size", self.out_size))

        self.use_augment = opt.get("use_augment", True)
        self.code_identifier = opt.get("code_identifier", "__NONE__")
        self.splits_root = Path(opt.get("splits_root", "datasets/srcaco2_folds"))

        valid_phases = ["train", "val", "test"]
        if self.phase not in valid_phases:
            raise ValueError(f"phase must be one of {valid_phases}, got {self.phase}")

        self.samples = []

        for cell in self.cells:
            dataset_name = (
                f"caco2_{self.phase}_X_{self.scale}"
                f"_in_{self.img_size}"
                f"_out_{self.out_size}"
                f"_cell_CELL{cell}"
            )

            fold_root = self.splits_root / dataset_name
            path_h_l = fold_root / "h_l.txt"

            if not path_h_l.is_file():
                raise FileNotFoundError(
                    f"Missing fold file: {path_h_l}\n"
                    f"Expected dataset folder: {fold_root}\n"
                    f"phase: {self.phase}, scale: {self.scale}, cell: CELL{cell}"
                )

            pairs_h_l = read_pairs(path_h_l)

            for h_key, l_key in pairs_h_l.items():
                h_rel = clean_key(h_key, self.code_identifier)
                l_rel = clean_key(l_key, self.code_identifier)

                h_path = self.data_root / self.ds_dir / h_rel
                l_path = self.data_root / self.ds_dir / l_rel

                self.samples.append(
                    {
                        "lq_path": str(l_path),
                        "gt_path": str(h_path),
                        "lq_key": l_key,
                        "gt_key": h_key,
                        "dataset_name": f"CELL{cell}",
                        "fold_root": str(fold_root),
                    }
                )


        split_percent = opt.get("split_percent", None)
        split_seed = int(opt.get("split_seed", 777))

        if split_percent is not None:
            split_percent = float(split_percent)

            if not (0 < split_percent <= 1):
                raise ValueError(
                    f"split_percent must be in (0, 1], got {split_percent}"
                )

            # rng = random.Random(split_seed)
            # rng.shuffle(self.samples)

            # n_keep = max(1, int(round(len(self.samples) * split_percent)))
            # self.samples = self.samples[:n_keep]
            n_keep = max(1, int(round(len(self.samples) * split_percent)))
            rng = random.Random(split_seed)

            indices = list(range(len(self.samples)))
            rng.shuffle(indices)

            self.samples = [self.samples[i] for i in indices[:n_keep]]

        max_samples = opt.get("max_samples", None)
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples > 0:
                self.samples = self.samples[:max_samples]

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No valid Caco-2 samples found.\n"
                f"splits_root: {self.splits_root}\n"
                f"scale: {self.scale}\n"
                f"cells: {self.cells}\n"
                f"phase: {self.phase}\n"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]

        gt = imread_gray(item["gt_path"])
        lq = imread_gray(item["lq_path"])

        gt = modcrop(gt, self.scale)

        if self.phase == "train" and self.gt_size is not None:
            lq, gt = paired_random_crop(lq, gt, self.gt_size, self.scale)

        if self.phase == "train" and self.use_augment:
            lq, gt = augment_pair(lq, gt)

        lq = torch.from_numpy(np.ascontiguousarray(lq)).unsqueeze(0).float()
        gt = torch.from_numpy(np.ascontiguousarray(gt)).unsqueeze(0).float()

        return {
            "lq": lq,
            "gt": gt,
            "lq_path": item["lq_path"],
            "gt_path": item["gt_path"],
            "dataset_name": item["dataset_name"],
        }
