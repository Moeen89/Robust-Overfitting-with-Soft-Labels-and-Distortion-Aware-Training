"""CIFAR-10 dataset utilities with deterministic stratified train/val splitting.

All tensors yielded by loaders in this module lie strictly in ``[0, 1]`` pixel
space (via ``transforms.ToTensor()`` without normalization). Input normalization
is performed inside :class:`src.model.CIFARResNet18` so that PGD perturbations,
SSIM measurements, and AutoAttack operate directly on valid ``[0, 1]`` images.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CIFAR10_TGZ_MD5: str = "c58f30108f718f92721af3b95e74349a"
CIFAR10_MIRRORS: Tuple[str, ...] = (
    "https://ossci-datasets.s3.amazonaws.com/cifar/cifar-10-python.tar.gz",
    "https://air-example-data.s3.us-west-2.amazonaws.com/cifar-10-python.tar.gz",
    "https://huggingface.co/datasets/liangnanying/cifar-10-python/resolve/main/cifar-10-python.tar.gz",
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
)


def _md5_file(path: str) -> str:
    """Compute hex MD5 checksum of a file in chunks."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_cifar10_downloaded(
    data_dir: str = "./data",
    mirrors: Sequence[str] = CIFAR10_MIRRORS,
) -> None:
    """Download and extract CIFAR-10 using fast Amazon S3 mirrors with fallback.

    Tries each URL in ``mirrors`` in order, verifies the official MD5 checksum
    (``c58f30108f718f92721af3b95e74349a``), and extracts ``cifar-10-batches-py``
    so subsequent ``torchvision.datasets.CIFAR10(..., download=True)`` calls
    succeed instantaneously without hitting slow university servers.

    Args:
        data_dir: Target root directory for CIFAR-10 files.
        mirrors: Ordered sequence of ``cifar-10-python.tar.gz`` mirror URLs.
    """
    extracted_marker = os.path.join(data_dir, "cifar-10-batches-py", "test_batch")
    if os.path.exists(extracted_marker):
        return

    os.makedirs(data_dir, exist_ok=True)
    tgz_path = os.path.join(data_dir, "cifar-10-python.tar.gz")

    if not (os.path.exists(tgz_path) and _md5_file(tgz_path) == CIFAR10_TGZ_MD5):
        last_err: Exception | None = None
        for url in mirrors:
            try:
                print(f"[CIFAR-10] Downloading from {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp, open(tgz_path, "wb") as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                if _md5_file(tgz_path) == CIFAR10_TGZ_MD5:
                    print(f"[CIFAR-10] Verified MD5 OK ({os.path.getsize(tgz_path)/1e6:.1f} MB).")
                    break
                print(f"[CIFAR-10] MD5 mismatch from {url}, trying next mirror...")
                os.remove(tgz_path)
            except Exception as exc:
                last_err = exc
                print(f"[CIFAR-10] Mirror failed ({exc}), trying next mirror...")
                if os.path.exists(tgz_path):
                    os.remove(tgz_path)
        else:
            raise RuntimeError(f"All CIFAR-10 mirrors failed. Last error: {last_err}")

    print(f"[CIFAR-10] Extracting {tgz_path} -> {data_dir} ...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    print("[CIFAR-10] Ready.")


CIFAR10_CLASSES: Tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Return standard CIFAR-10 training and evaluation transforms in [0, 1].

    Returns:
        A tuple ``(train_transform, eval_transform)`` where ``train_transform``
        applies random 32x32 cropping with 4-pixel padding and random horizontal
        flips, while ``eval_transform`` converts directly to ``[0, 1]`` tensors.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    eval_transform = transforms.Compose([transforms.ToTensor()])
    return train_transform, eval_transform


def get_stratified_split_indices(
    targets: List[int] | np.ndarray,
    val_size: int = 1000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a deterministic class-stratified train/validation index split.

    Args:
        targets: Sequence of integer class labels for the full training set.
        val_size: Total number of validation images to hold out (default 1,000,
            i.e., 100 per class on CIFAR-10).
        seed: Fixed random seed so every model sees the exact same split.

    Returns:
        A tuple ``(train_indices, val_indices)`` of sorted 1D NumPy arrays.

    Raises:
        ValueError: If ``val_size`` is not divisible by the number of classes.
    """
    targets_arr = np.asarray(targets)
    classes = np.unique(targets_arr)
    num_classes = len(classes)
    if val_size % num_classes != 0:
        raise ValueError(
            f"val_size ({val_size}) must be divisible by num_classes ({num_classes})."
        )
    per_class = val_size // num_classes
    rng = np.random.default_rng(seed)

    train_idx: List[np.ndarray] = []
    val_idx: List[np.ndarray] = []
    for cls in classes:
        cls_indices = np.where(targets_arr == cls)[0]
        perm = rng.permutation(cls_indices)
        val_idx.append(perm[:per_class])
        train_idx.append(perm[per_class:])

    train_indices = np.sort(np.concatenate(train_idx))
    val_indices = np.sort(np.concatenate(val_idx))
    return train_indices, val_indices


def get_train_val_test_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    eval_batch_size: int = 256,
    val_size: int = 1000,
    seed: int = 42,
    num_workers: int = 2,
    download: bool = True,
) -> Dict[str, DataLoader]:
    """Construct CIFAR-10 train, validation, and test DataLoaders.

    The validation set uses unaugmented images (``eval_transform``), while the
    49,000-image training split uses standard CIFAR-10 data augmentation.

    Args:
        data_dir: Directory containing or receiving CIFAR-10 files.
        batch_size: Batch size for the training loader.
        eval_batch_size: Batch size for validation and test loaders.
        val_size: Number of training images held out for validation (1,000).
        seed: Seed governing the stratified train/val split.
        num_workers: Number of worker processes per DataLoader.
        download: Whether to download CIFAR-10 if missing.

    Returns:
        Dictionary with keys ``"train"``, ``"val"``, and ``"test"``.
    """
    if download:
        ensure_cifar10_downloaded(data_dir)
    train_tf, eval_tf = get_transforms()

    full_train_aug = datasets.CIFAR10(
        root=data_dir, train=True, download=download, transform=train_tf
    )
    full_train_clean = datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=eval_tf
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=download, transform=eval_tf
    )

    train_idx, val_idx = get_stratified_split_indices(
        full_train_aug.targets, val_size=val_size, seed=seed
    )

    train_subset = Subset(full_train_aug, train_idx.tolist())
    val_subset = Subset(full_train_clean, val_idx.tolist())

    pin_memory = torch.cuda.is_available()
    persist = num_workers > 0
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persist,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def get_train_probe_loader(
    data_dir: str = "./data",
    num_samples: int = 5000,
    batch_size: int = 128,
    val_size: int = 1000,
    seed: int = 42,
    num_workers: int = 2,
    download: bool = True,
) -> DataLoader:
    """Return an unaugmented, deterministic subset of training images.

    Used in Part A Task 3 (evaluating Clean, AT-4, and AT-8 references on 5,000
    training images crafted against Soft-4) and Part B (computing SSIM
    calibration constants ``c`` and ``r_bar`` on 5,000 training images crafted
    against AT-8). Samples are drawn exclusively from the 49,000-image training
    split (disjoint from the 1,000-image validation set) in a class-stratified,
    reproducible order.

    Args:
        data_dir: Directory containing CIFAR-10 files.
        num_samples: Number of training images to select (default 5,000).
        batch_size: Evaluation batch size.
        val_size: Validation hold-out size matching training split.
        seed: Seed matching the training split.
        num_workers: Number of DataLoader workers.
        download: Whether to download CIFAR-10 if missing.

    Returns:
        Non-shuffled ``DataLoader`` over ``num_samples`` unaugmented training
        images in ``[0, 1]`` pixel space.
    """
    if download:
        ensure_cifar10_downloaded(data_dir)
    _, eval_tf = get_transforms()
    full_train_clean = datasets.CIFAR10(
        root=data_dir, train=True, download=download, transform=eval_tf
    )
    train_idx, _ = get_stratified_split_indices(
        full_train_clean.targets, val_size=val_size, seed=seed
    )

    targets_arr = np.asarray(full_train_clean.targets)
    rng = np.random.default_rng(seed + 1000)
    per_class = num_samples // 10
    probe_indices: List[np.ndarray] = []
    for cls in range(10):
        cls_train = train_idx[targets_arr[train_idx] == cls]
        perm = rng.permutation(cls_train)
        probe_indices.append(perm[:per_class])

    selected = np.sort(np.concatenate(probe_indices))
    subset = Subset(full_train_clean, selected.tolist())
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def get_first_k_test_loader(
    data_dir: str = "./data",
    k: int = 1000,
    batch_size: int = 256,
    num_workers: int = 2,
    download: bool = True,
) -> DataLoader:
    """Return a DataLoader for the first ``k`` CIFAR-10 test images.

    Matches the assignment metric specification: AutoAttack and comparative
    PGD-20 are evaluated on the first 1,000 test images (indices ``0..999``).

    Args:
        data_dir: Directory containing CIFAR-10 files.
        k: Number of leading test samples (default 1,000).
        batch_size: Evaluation batch size.
        num_workers: Number of DataLoader workers.
        download: Whether to download CIFAR-10 if missing.

    Returns:
        Non-shuffled ``DataLoader`` over ``test_set[:k]``.
    """
    if download:
        ensure_cifar10_downloaded(data_dir)
    _, eval_tf = get_transforms()
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=download, transform=eval_tf
    )
    subset = Subset(test_set, list(range(k)))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
