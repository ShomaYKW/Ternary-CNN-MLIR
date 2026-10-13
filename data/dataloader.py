import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

# CIFAR-10 per-channel statistics (train split). Reuse these in export/MLIR: normalization stays outside the model.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

N_TRAIN = 45000  # remaining 5000 of the official train split -> validation


def get_cifar10_loaders(root="./data", batch_size=128, num_workers=2, seed=0, split_seed=0):
    """Return (train_loader, val_loader, test_loader) with a fixed 45k/5k/10k split.

    seed only controls the shuffle order; split_seed fixes the train/val partition
    (keep it at 0 so every run is evaluated on the same val set).
    """

    # train: augmentation for generalization
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    # val/test: normalization only, for fair evaluation
    transform_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Same train split loaded twice, so the val subset gets eval transforms (no augmentation)
    train_full = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform_train)
    val_full = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform_eval)
    test_dataset = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=transform_eval)

    # Fixed-seed index split: identical train/val partition across every run
    idx = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(split_seed)).tolist()
    train_dataset = Subset(train_full, idx[:N_TRAIN])
    val_dataset = Subset(val_full, idx[N_TRAIN:])

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0)

    # shuffle removes ordering bias; seeded generator makes the shuffle order reproducible
    train_loader = DataLoader(train_dataset, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **common)
    # fixed order for reproducible evaluation
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    return train_loader, val_loader, test_loader