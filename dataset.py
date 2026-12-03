import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASSES = [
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
]
CLASS_NAMES_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]

DEFAULT_DATA = Path(os.environ.get("CIFAR_DATA", "/workspace/data/cifar10"))


def build_transforms(augment=True):
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    if augment:
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                transforms.ToTensor(),
                normalize,
                transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
            ]
        )
    else:
        train_tf = transforms.Compose([transforms.ToTensor(), normalize])
    eval_tf = transforms.Compose([transforms.ToTensor(), normalize])
    return train_tf, eval_tf


def get_loaders(
    data_dir=None,
    batch_size=128,
    num_workers=2,
    val_ratio=0.1,
    seed=2026,
    augment=True,
):
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA
    data_dir.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = build_transforms(augment=augment)
    raw = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=None)
    n = len(raw)
    n_val = int(n * val_ratio)
    n_train = n - n_val
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g).tolist()
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    train_set = datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=train_tf)
    val_set = datasets.CIFAR10(root=str(data_dir), train=True, download=False, transform=eval_tf)
    test_set = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=eval_tf)

    train_set = Subset(train_set, train_idx)
    val_set = Subset(val_set, val_idx)
    kw = dict(
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        kw["prefetch_factor"] = 2
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False, **kw)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **kw)
    return train_loader, val_loader, test_loader, n_train, n_val
