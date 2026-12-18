"""
NEU-CLS dataset loading for DARTS search.

Expected folder structure (correctly-sourced NEU-CLS classification release):
    data/NEU-CLS-final/train/images/<class_name>/*.bmp
    data/NEU-CLS-final/validation/images/<class_name>/*.bmp

We only use the images/ subfolders -- the annotations/ folders (XML
bounding boxes) are for the detection variant of this dataset and are
not needed for classification.

NEU-CLS images are grayscale (1 channel), but our Network's stem is
built for 3-channel input (following the original DARTS/CIFAR-10
convention). Rather than changing the stem, we convert grayscale ->
3-channel by repeating the single channel, via transforms.Grayscale
(num_output_channels=3). This keeps model_search.py unchanged and is
the standard, low-risk fix for adapting a CIFAR-style stem to
single-channel domains.

Images are resized to 96x96 (from native 200x200) to keep the search
computationally tractable on limited GPU memory (laptop OOM, Colab
free-tier T4). This is a deliberate resolution/compute tradeoff, not
an oversight -- document it as such in the methodology chapter.
"""

import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split


# Real computed NEU-CLS statistics (grayscale, replicated across 3 channels),
# computed directly against the corrected NEU-CLS-final/train data at 96x96
# resolution -- not an inherited approximation from the earlier dataset version.
NEU_MEAN = [0.5001364946365356] * 3
NEU_STD = [0.16627439856529236] * 3

IMG_SIZE = 96


class AddGaussianNoise:
    """
    Additive Gaussian noise on a [0, 1] image tensor (pixel scale, so std 0.1 is
    about 26 gray levels). The same noise value goes into all three channels,
    because the channels are copies of one gray channel. Result is clipped to [0, 1].
    """

    def __init__(self, std):
        self.std = std

    def __call__(self, x):
        n = torch.randn(1, x.shape[1], x.shape[2]) * self.std
        return (x + n).clamp(0.0, 1.0)


class FixedNoiseDataset(torch.utils.data.Dataset):
    """
    Test set with noise that is the same in every run: image i always gets the
    noise drawn from seed + i, so all arms and seeds are tested on identical
    noisy images. `base` must be an ImageFolder whose transform stops before
    Normalize (the normalisation is applied here, after the noise).
    """

    def __init__(self, base, std, seed):
        self.base, self.std, self.seed = base, std, seed
        self.norm = transforms.Normalize(NEU_MEAN, NEU_STD)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        g = torch.Generator().manual_seed(self.seed + i)
        n = torch.randn(1, x.shape[1], x.shape[2], generator=g) * self.std
        return self.norm((x + n).clamp(0.0, 1.0)), y

    def __getattr__(self, name):
        # targets, samples, classes ... of the wrapped ImageFolder
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)


def get_transforms(noise_std=0.0):
    """
    noise_std > 0 adds fresh Gaussian noise to every training-side image each time
    it is loaded (applies to the weight-training half and the architecture-validation
    half). With noise_std = 0 the transforms are exactly the ones used before.
    """
    steps = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),   # defects have no canonical "up" on a rolled strip
        transforms.ToTensor(),
    ]
    if noise_std > 0:
        steps.append(AddGaussianNoise(noise_std))
    steps.append(transforms.Normalize(NEU_MEAN, NEU_STD))
    train_transform = transforms.Compose(steps)

    eval_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(NEU_MEAN, NEU_STD),
    ])

    return train_transform, eval_transform


def _make_test_set(data_root, eval_transform, noise_std, noise_seed):
    root = f'{data_root}/validation/images'
    if noise_std <= 0:
        return datasets.ImageFolder(root=root, transform=eval_transform)
    pre = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    return FixedNoiseDataset(datasets.ImageFolder(root=root, transform=pre), noise_std, noise_seed)


def _kept_indices(targets, classes, reduce_class, reduce_fraction, seed):
    """
    DP2 imbalance: keep only `reduce_fraction` of the training images of one class.
    The same images are dropped for every run (fixed by `seed`), so all arms and
    all seeds see the same reduced training set. The test set is never touched.
    """
    idx = np.arange(len(targets))
    if reduce_class is None or reduce_fraction >= 1.0:
        return idx
    if reduce_class not in classes:
        raise SystemExit(f'data.reduce_class {reduce_class!r} is not one of {classes}')
    c = classes.index(reduce_class)
    cls_idx = idx[targets == c]
    k = max(1, int(round(reduce_fraction * len(cls_idx))))
    keep_cls = np.random.RandomState(seed).permutation(cls_idx)[:k]
    return np.sort(np.concatenate([idx[targets != c], keep_cls]))


def _oversample(subset, labels, seed):
    """
    Random oversampling: repeat randomly drawn images of the smaller classes
    (with replacement) until every class has as many as the largest class.
    labels: class label of each element of `subset`, in order.
    """
    labels = np.asarray(labels)
    classes_present, counts = np.unique(labels, return_counts=True)
    target = counts.max()
    rng = np.random.RandomState(seed)
    positions = list(range(len(labels)))
    for c, n in zip(classes_present, counts):
        if n < target:
            pool = np.where(labels == c)[0]
            positions += rng.choice(pool, target - n, replace=True).tolist()
    return Subset(subset, positions)


def _counts(labels, n_classes):
    return np.bincount(np.asarray(labels), minlength=n_classes).tolist()


def get_neu_cls_loaders(data_root, batch_size=32, val_split_for_arch=0.5, num_workers=0,
                        split_seed=42, reduce_class=None, reduce_fraction=1.0, oversample_train=False,
                        noise_std=0.0, noise_seed=1234):
    """
    data_root: path to the NEU-CLS folder, e.g. 'data/NEU-CLS-final'
               (expects data_root/train/images/<class>/*.bmp and
                data_root/validation/images/<class>/*.bmp)

    DARTS's bilevel search needs its OWN train/val split (separate from
    any final-evaluation test set). So we split the dataset's train/
    folder in half:
      - one half -> DARTS's "train" set (updates weights w)
      - other half -> DARTS's "val" set (updates architecture alpha)
    The dataset's own validation/ folder is kept completely separate,
    reserved as a genuine held-out test set for final, unbiased
    reporting.

    DP2 options: reduce_class/reduce_fraction thin out one class before the split;
    oversample_train balances the weight-training half only (the architecture-
    validation half and the test set keep their natural class shares).

    Returns train_loader, arch_val_loader, test_loader, classes, info
    (info holds class counts per set, for the run log).
    """
    train_transform, eval_transform = get_transforms(noise_std)

    full_train = datasets.ImageFolder(root=f'{data_root}/train/images', transform=train_transform)
    test_set = _make_test_set(data_root, eval_transform, noise_std, noise_seed)
    classes = full_train.classes
    targets = np.array(full_train.targets)

    keep = _kept_indices(targets, classes, reduce_class, reduce_fraction, split_seed)
    base = Subset(full_train, keep.tolist())

    n_total = len(base)
    n_arch_val = int(n_total * val_split_for_arch)
    n_train = n_total - n_arch_val

    generator = torch.Generator().manual_seed(split_seed)  # reproducible split, independent of the run seed
    train_subset, arch_val_subset = random_split(base, [n_train, n_arch_val], generator=generator)

    kept_targets = targets[keep]
    train_labels = kept_targets[np.array(train_subset.indices)]
    val_labels = kept_targets[np.array(arch_val_subset.indices)]
    info = {
        'classes': classes,
        'search_train_counts': _counts(train_labels, len(classes)),
        'arch_val_counts': _counts(val_labels, len(classes)),
        'test_counts': _counts(test_set.targets, len(classes)),
        'noise_std': noise_std,
    }
    if oversample_train:
        train_subset = _oversample(train_subset, train_labels, split_seed)
        extra = train_labels[np.array(train_subset.indices[len(train_labels):], dtype=int)]
        info['search_train_counts_after_oversampling'] = _counts(
            np.concatenate([train_labels, extra]), len(classes))

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    arch_val_loader = DataLoader(arch_val_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, arch_val_loader, test_loader, classes, info


def get_retrain_loaders(data_root, batch_size=16, num_workers=0, split_seed=42,
                        reduce_class=None, reduce_fraction=1.0, oversample=False,
                        noise_std=0.0, noise_seed=1234):
    """
    Final retrain: the whole (possibly thinned) train folder, no search split.
    Returns train_loader, test_loader, classes, test_set, info.
    """
    train_transform, eval_transform = get_transforms(noise_std)
    full_train = datasets.ImageFolder(root=f'{data_root}/train/images', transform=train_transform)
    test_set = _make_test_set(data_root, eval_transform, noise_std, noise_seed)
    classes = full_train.classes
    targets = np.array(full_train.targets)

    keep = _kept_indices(targets, classes, reduce_class, reduce_fraction, split_seed)
    train_set = Subset(full_train, keep.tolist())
    labels = targets[keep]
    info = {'classes': classes,
            'retrain_counts': _counts(labels, len(classes)),
            'test_counts': _counts(test_set.targets, len(classes)),
            'noise_std': noise_std}
    if oversample:
        train_set = _oversample(train_set, labels, split_seed)
        extra = labels[np.array(train_set.indices[len(labels):], dtype=int)]
        info['retrain_counts_after_oversampling'] = _counts(np.concatenate([labels, extra]), len(classes))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader, classes, test_set, info
