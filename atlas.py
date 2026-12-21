# Copyright (c) 2026, Omar Shazley
# BSD 2-Clause License, see LICENSE.
"""AAL atlas (116 regions) placed on the 193 x 229 x 193 scan grid, with region names."""

import os

import nibabel as nib
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
AAL_PATH = os.path.join(ROOT, 'data', 'aal.nii.gz')
MASK_PATH = os.path.join(ROOT, 'data', 'binary_brain_mask.nii.gz')

# Standard AAL order: odd labels are left hemisphere, even labels right.
_BASE = ['Precentral', 'Frontal_Sup', 'Frontal_Sup_Orb', 'Frontal_Mid', 'Frontal_Mid_Orb',
         'Frontal_Inf_Oper', 'Frontal_Inf_Tri', 'Frontal_Inf_Orb', 'Rolandic_Oper', 'Supp_Motor_Area',
         'Olfactory', 'Frontal_Sup_Medial', 'Frontal_Med_Orb', 'Rectus', 'Insula', 'Cingulum_Ant',
         'Cingulum_Mid', 'Cingulum_Post', 'Hippocampus', 'ParaHippocampal', 'Amygdala', 'Calcarine',
         'Cuneus', 'Lingual', 'Occipital_Sup', 'Occipital_Mid', 'Occipital_Inf', 'Fusiform',
         'Postcentral', 'Parietal_Sup', 'Parietal_Inf', 'SupraMarginal', 'Angular', 'Precuneus',
         'Paracentral_Lobule', 'Caudate', 'Putamen', 'Pallidum', 'Thalamus', 'Heschl', 'Temporal_Sup',
         'Temporal_Pole_Sup', 'Temporal_Mid', 'Temporal_Pole_Mid', 'Temporal_Inf',
         'Cerebelum_Crus1', 'Cerebelum_Crus2', 'Cerebelum_3', 'Cerebelum_4_5', 'Cerebelum_6',
         'Cerebelum_7b', 'Cerebelum_8', 'Cerebelum_9', 'Cerebelum_10']
_VERMIS = ['Vermis_1_2', 'Vermis_3', 'Vermis_4_5', 'Vermis_6', 'Vermis_7', 'Vermis_8', 'Vermis_9', 'Vermis_10']
AAL_NAMES = {}
for k, base in enumerate(_BASE):
    AAL_NAMES[2 * k + 1] = base + '_L'
    AAL_NAMES[2 * k + 2] = base + '_R'
for k, name in enumerate(_VERMIS):
    AAL_NAMES[109 + k] = name

# Medial temporal lobe: the regions where Alzheimer's atrophy typically starts.
MEDIAL_TEMPORAL = [37, 38, 39, 40]  # hippocampus and parahippocampal gyrus, left and right


def load_aal(target_shape=(193, 229, 193), method='header'):
    """AAL labels on the scan grid.

    method='header': place the atlas using the offset between the two files' NIfTI headers
                     (no stretching; 1 mm voxels in both).
    method='stretch': resize the atlas to the scan shape with nearest-neighbor zoom, as the
                      original pipeline did. Kept only to compare the two placements.
    """
    img = nib.load(AAL_PATH)
    aal = np.asarray(img.dataobj).astype(np.int16)
    if method == 'stretch':
        from utils import resize_image
        return resize_image(aal, target_shape, interpolation=0).astype(np.int16)
    offset = np.round(img.affine[:3, 3] - nib.load(MASK_PATH).affine[:3, 3]).astype(int)
    out = np.zeros(target_shape, dtype=np.int16)
    src = [slice(max(-o, 0), min(s, t - o)) for o, s, t in zip(offset, aal.shape, target_shape)]
    dst = [slice(max(o, 0), max(o, 0) + (sl.stop - sl.start)) for o, sl in zip(offset, src)]
    out[tuple(dst)] = aal[tuple(src)]
    return out


def region_masks(aal, labels=None):
    """Dict label -> boolean mask, for every label present (or the given labels)."""
    labels = [l for l in np.unique(aal) if l > 0] if labels is None else labels
    return {int(l): aal == l for l in labels}


def mean_relevance_per_region(heatmap, aal, brain_mask=None):
    """Mean relevance inside each AAL region, sorted high to low, as a pandas Series."""
    import pandas as pd
    h = np.asarray(heatmap, dtype=np.float64)
    labels = aal.ravel()
    values = h.ravel()
    if brain_mask is not None:
        keep = np.asarray(brain_mask).ravel() > 0
        labels, values = labels[keep], values[keep]
    sums = np.bincount(labels, weights=values, minlength=117)
    counts = np.bincount(labels, minlength=117)
    idx = np.arange(1, 117)
    mean = np.where(counts[idx] > 0, sums[idx] / np.maximum(counts[idx], 1), np.nan)
    return pd.Series(mean, index=[AAL_NAMES[i] for i in idx], name='mean relevance').dropna().sort_values(ascending=False)