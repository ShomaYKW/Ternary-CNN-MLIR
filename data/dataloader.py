import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from pathlib import Path

# CIFAR-10 per-channel statistics 
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

N_TRAIN = 45000  # remaining 5000 of the official train split used for validation
REPO_ROOT = Path(__file__).resolve().parents[1]
# Folder holding cifar-10-python.tar.gz and/or the extracted cifar-10-batches-py/ (this data/ folder).
DATA_ROOT = Path(__file__).resolve().parent
ARCHIVE = "cifar-10-python.tar.gz"
EXTRACTED = "cifar-10-batches-py"


def prepare_root(root=DATA_ROOT) -> Path:
    """Return the dataset folder, extracting the local archive on first use (never downloads).
    Relative paths are resolved against the repo root, so it works from any working directory.
    """
    root = Path(root)
    if not root.is_absolute():
        root = REPO_ROOT / root
    if root.is_file():  # tolerate being given the .tar.gz itself
        root = root.parent
    if not (root / EXTRACTED).is_dir():
        archive = root / ARCHIVE
        if not archive.is_file():
            raise FileNotFoundError(
                f"CIFAR-10 not found: expected {root / EXTRACTED}/ or {archive}")
        print(f"Extracting {archive} -> {root / EXTRACTED}/ (first run only)")
        torchvision.datasets.utils.extract_archive(str(archive), str(root))
    return root


# process CIAF10 for test, train and eval dataset
def get_cifar10_loaders(root=DATA_ROOT, batch_size=128, num_workers=2, seed=0, split_seed=0):
    root = prepare_root(root)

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

    # Same train split loaded twice, so the val subset gets eval transforms 
    train_full = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=transform_train)
    val_full = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=transform_eval)
    test_dataset = torchvision.datasets.CIFAR10(root=root, train=False, download=False, transform=transform_eval)

    #  identical train/val partition across every run
    idx = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(split_seed)).tolist()
    train_dataset = Subset(train_full, idx[:N_TRAIN])
    val_dataset = Subset(val_full, idx[N_TRAIN:])

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0)

    # shuffle removes ordering bias
    train_loader = DataLoader(train_dataset, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **common)
    
    # fixed order for reproducible evaluation
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    return train_loader, val_loader, test_loader