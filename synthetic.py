# Copyright (c) 2026, Omar Shazley
# BSD 2-Clause License, see LICENSE.
"""Synthetic brain volumes with a known ground truth, for testing the MRI pipeline without ADNI data.

Each volume is built from the brain mask and the AAL atlas on the 193 x 229 x 193 grid:
gray matter regions, darker than the surrounding tissue, plus a smooth per-subject intensity
field and voxel noise. "Alzheimer's" volumes have reduced intensity (simulated atrophy) in the
hippocampus and parahippocampal gyrus. A random bright blob appears in half of all volumes,
regardless of label, as a distractor that an honest heatmap should ignore.

Volumes are generated on the fly from a per-index seed, so the dataset needs almost no memory
and every volume is reproducible.
"""

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

import atlas
import utils

SHAPE = (193, 229, 193)


class SyntheticBrains(Dataset):
    """labels: sequence of 0 (control) / 1 (Alzheimer's). Volume i uses seed base_seed + i."""

    def __init__(self, labels, base_seed=0, atrophy=(0.35, 0.55), control_atrophy=(0.0, 0.05),
                 noise=0.05, field=0.10, distractor_prob=0.5):
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        self.base_seed = base_seed
        self.atrophy, self.control_atrophy = atrophy, control_atrophy
        self.noise, self.field, self.distractor_prob = noise, field, distractor_prob

        self.mask = utils.load_nifti(atlas.MASK_PATH) > 0
        self.aal = atlas.load_aal(SHAPE, method='header')
        self.target = np.isin(self.aal, atlas.MEDIAL_TEMPORAL)          # ground-truth region
        template = np.where(self.mask, 0.8, 0.0)                       # "white matter" level
        template[(self.aal > 0) & self.mask] = 0.5                     # gray matter regions
        self.template = ndimage.gaussian_filter(template, 1.0).astype(np.float32)
        self._distractor_sites = np.argwhere(self.mask & ~self.target)  # computed once
        self.info = {}  # per-index details: atrophy severity and distractor position
        self.mean, self.std = 0.0, 1.0  # voxel-wise normalization, set with fit_normalization

    def fit_normalization(self, num_sample=40, seed=0):
        """Voxel-wise mean and std over a sample of this dataset, as in the real ADNI pipeline.
        Fit on the training set only, then copy to the test set."""
        idx = np.random.default_rng(seed).choice(len(self), min(num_sample, len(self)), replace=False)
        total = total_sq = None
        for i in idx:
            v = self.volume(i).astype(np.float64)
            total = v if total is None else total + v
            total_sq = v ** 2 if total_sq is None else total_sq + v ** 2
        n = len(idx)
        self.mean = (total / n).astype(np.float32)
        self.std = np.sqrt(np.maximum(total_sq / n - (total / n) ** 2, 0)).astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def volume(self, idx):
        """Raw volume (numpy, no channel dimension) for index idx."""
        rng = np.random.default_rng(self.base_seed + int(idx))
        label = int(self.labels[idx])
        v = self.template * rng.uniform(0.9, 1.1)

        # Smooth intensity field, different for every subject.
        low = rng.normal(0, 1, (8, 9, 8))
        v = v * (1 + self.field * ndimage.zoom(low, np.array(SHAPE) / low.shape, order=1)[:SHAPE[0], :SHAPE[1], :SHAPE[2]])

        # Simulated atrophy of the medial temporal lobe.
        lo, hi = self.atrophy if label == 1 else self.control_atrophy
        severity = rng.uniform(lo, hi)
        v[self.target] *= (1 - severity)

        # Label-independent distractor: a bright sphere somewhere in the brain.
        center = None
        if rng.random() < self.distractor_prob:
            sites = self._distractor_sites
            center = tuple(int(c) for c in sites[rng.integers(len(sites))])  # copy, not a view
            r = 8
            sl = tuple(slice(max(c - r, 0), min(c + r + 1, s)) for c, s in zip(center, SHAPE))
            grid = np.ogrid[sl]
            ball = sum((g - c) ** 2 for g, c in zip(grid, center)) <= r ** 2
            v[sl][ball] += 0.4

        v = v + rng.normal(0, self.noise, SHAPE).astype(np.float32)
        v = (v * self.mask).astype(np.float32)
        self.info[int(idx)] = {'severity': severity, 'distractor_center': center}
        return v

    def __getitem__(self, idx):
        v = (self.volume(idx) - self.mean) / (self.std + 1e-10)
        return torch.from_numpy(v.astype(np.float32)[None]), self.labels[idx]

    def get_raw_image(self, idx):
        """Volume without normalization or channel dimension (for plotting)."""
        return self.volume(idx)


def make_split(n_train=100, n_test=40, seed=0):
    """Balanced train and test sets with different seeds, so no volume appears in both."""
    rng = np.random.default_rng(seed)
    train_labels = rng.permutation([0, 1] * (n_train // 2))
    test_labels = rng.permutation([0, 1] * (n_test // 2))
    return (SyntheticBrains(train_labels, base_seed=10_000 + seed * 1000),
            SyntheticBrains(test_labels, base_seed=90_000 + seed * 1000))