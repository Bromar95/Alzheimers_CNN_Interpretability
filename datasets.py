# Copyright (c) 2018, Johannes Rieke
# Copyright (c) 2026, Omar Shazley (modifications and extensions)
# BSD 2-Clause License, see LICENSE.
"""ADNI data tables, patient-wise splits and PyTorch datasets for 3D MRI scans."""

import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from tabulate import tabulate
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import utils

# Paths are relative to this file, so imports work from any working directory.
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data')
ADNI_DIR = os.path.join(DATA_DIR, 'ADNI')
MASK_PATH = os.path.join(DATA_DIR, 'binary_brain_mask.nii.gz')

_mask = None


def get_mask():
    """Binary brain mask (193 x 229 x 193) used to remove the skull. Loaded once, on first use."""
    global _mask
    if _mask is None:
        _mask = utils.load_nifti(MASK_PATH)
    return _mask


# ------------------------- ADNI data tables ---------------------------------

table_3T = os.path.join(ADNI_DIR, 'ADNI_tables/customized/DxByImgClean_CompleteAnnual2YearVisitList_3T.csv')
image_dir_3T = os.path.join(ADNI_DIR, 'ADNI_2Yr_3T_preprocessed')
corrupt_images_3T = ['037_S_0501/Baseline', '037_S_0501/Month12', '037_S_0501/Month24', '051_S_1123/Baseline',
                     '051_S_1123/Month12', '051_S_1123/Month24', '116_S_0649/Month12', '116_S_0649/Month24',
                     '116_S_1232/Baseline', '027_S_1387/Baseline', '027_S_1387/Month12', '027_S_1387/Month24',
                     '116_S_0382/Baseline', '027_S_0404/Baseline', '027_S_0404/Month24', '027_S_1385/Month12',
                     '023_S_0376/Month12', '023_S_0030/Baseline', '023_S_0030/Month24', '023_S_1247/Baseline',
                     '023_S_1247/Month12', '027_S_1082/Month24', '018_S_0450/Baseline', '005_S_0572/Baseline',
                     '005_S_0572/Month12', '005_S_0572/Month24']

table_15T = os.path.join(ADNI_DIR, 'ADNI_tables/customized/DxByImgClean_CompleteAnnual2YearVisitList_1_5T.csv')
image_dir_15T = os.path.join(ADNI_DIR, 'ADNI_2Yr_15T_quick_preprocessed')
corrupt_images_15T = ['067_S_0077/Screening']


def get_image_filepath(df_row, root_dir=''):
    """Expected path of the preprocessed scan described by one table row:
    <PTID>/<Visit>/<PTID>_<Scan.Date>_<Visit>_<Image.ID>_<DX>_Warped.nii.gz"""
    visit = df_row['Visit'].replace(' ', '')
    filename = '{}_{}_{}_{}_{}_Warped.nii.gz'.format(
        df_row['PTID'], df_row['Scan.Date'].replace('/', '-'), visit, df_row['Image.ID'], df_row['DX'])
    return os.path.join(root_dir, df_row['PTID'], visit, filename)


def load_data_table(table, image_dir, corrupt_images=None, require_files=True, verbose=True):
    """Read an ADNI table, add file paths, and remove corrupt, missing (if require_files) and MCI scans.

    Set require_files=False to audit the table without the scans on disk.
    """
    say = print if verbose else (lambda *a, **k: None)
    df = pd.read_csv(table)
    say(f'Loaded {os.path.basename(table)}: {len(df)} images')
    df['filepath'] = df.apply(lambda row: get_image_filepath(row, image_dir), axis=1)

    if corrupt_images:
        before = len(df)
        key = df['PTID'] + '/' + df['Visit'].str.replace(' ', '', regex=False)
        df = df[~key.isin(corrupt_images)]
        say(f'Removed {before - len(df)} images with failed preprocessing')

    if require_files:
        before = len(df)
        df = df[df['filepath'].map(os.path.exists)]
        say(f'Removed {before - len(df)} images whose file is missing')

    before = len(df)
    df = df[df['DX'] != 'MCI']
    say(f'Removed {before - len(df)} MCI images')
    say(f'Final table: {len(df)} images from {df["PTID"].nunique()} patients\n')
    return df.reset_index(drop=True)


def load_data_table_15T(require_files=True, verbose=True):
    return load_data_table(table_15T, image_dir_15T, corrupt_images_15T, require_files, verbose)


def load_data_table_3T(require_files=True, verbose=True):
    return load_data_table(table_3T, image_dir_3T, corrupt_images_3T, require_files, verbose)


def load_data_table_both(require_files=True, verbose=True):
    """Both field strengths combined. Patients appear in both tables, so always split by PTID."""
    df = pd.concat([load_data_table_15T(require_files, verbose), load_data_table_3T(require_files, verbose)])
    return df.reset_index(drop=True)


# --------------------------- Patient-wise splits ----------------------------

def patient_labels(df):
    """One label per patient: 1 if the patient has any Alzheimer's (Dementia) scan, else 0.
    Patients keep their order of first appearance in the table, so seeded splits are reproducible."""
    ad = set(df.loc[df['DX'] == 'Dementia', 'PTID'])
    order = pd.unique(np.asarray(df['PTID'], dtype=object))
    return pd.Series([int(p in ad) for p in order], index=order, name='AD')


def patient_split(df, test_patients_per_class=30, seed=0):
    """Hold out a fixed number of patients per class; all of a patient's scans stay together."""
    labels = patient_labels(df)
    ad = np.asarray(labels[labels == 1].index, dtype=object)
    cn = np.asarray(labels[labels == 0].index, dtype=object)
    ad_train, ad_test = train_test_split(ad, test_size=test_patients_per_class, random_state=seed)
    cn_train, cn_test = train_test_split(cn, test_size=test_patients_per_class, random_state=seed)
    train, test = np.concatenate([ad_train, cn_train]), np.concatenate([ad_test, cn_test])
    assert not set(train) & set(test), 'A patient is in both train and test'
    return train, test


def patient_kfold(df, n_splits=5, seed=0):
    """Stratified k-fold over patients (not images). Yields (train_patients, test_patients)."""
    labels = patient_labels(df)
    patients, y = np.asarray(labels.index, dtype=object), labels.values
    for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(patients, y):
        assert not set(patients[tr]) & set(patients[te])
        yield patients[tr], patients[te]


def get_stats(df):
    ad, cn = df[df['DX'] == 'Dementia'], df[df['DX'] == 'CN']
    return [len(df), len(ad), len(cn), df['PTID'].nunique(), ad['PTID'].nunique(), cn['PTID'].nunique()]


def print_df_stats(df, df_train, df_val):
    """Images and patients per class in the full table and each split."""
    headers = ['Images', '-> AD', '-> CN', 'Patients', '-> AD', '-> CN']
    rows = [[name] + get_stats(d) for name, d in [('All', df), ('Train', df_train), ('Test', df_val)]]
    print(tabulate(rows, headers=headers), '\n')


# -------------------------- PyTorch datasets --------------------------------

class ADNIDataset(Dataset):
    """MRI scans and labels (1 = Alzheimer's, 0 = control), skull-stripped with the brain mask
    and normalized voxel-wise with mean and std from the training set."""

    def __init__(self, filenames, labels, mask=None, transform=None):
        self.filenames = list(filenames)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        self.mask = mask
        self.transform = transform
        self.mean, self.std = 0, 1

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        arr = utils.load_nifti(self.filenames[idx], mask=self.mask)
        arr = (arr - self.mean) / (self.std + 1e-10)
        x = torch.as_tensor(arr[None], dtype=torch.float32)  # add channel dimension
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[idx]

    def image_shape(self):
        return utils.load_nifti(self.filenames[0], mask=self.mask).shape

    def fit_normalization(self, num_sample=None, show_progress=False, seed=0):
        """Voxel-wise mean and std over (a sample of) this dataset. Call on the training set only."""
        num_sample = len(self) if num_sample is None else min(num_sample, len(self))
        files = np.random.default_rng(seed).choice(self.filenames, num_sample, replace=False)
        total = total_sq = None
        for f in (tqdm(files, desc='normalization') if show_progress else files):
            a = utils.load_nifti(f, mask=self.mask).astype(np.float64)
            total = a if total is None else total + a
            total_sq = a ** 2 if total_sq is None else total_sq + a ** 2
        self.mean = (total / num_sample).astype(np.float32)
        self.std = np.sqrt(np.maximum(total_sq / num_sample - self.mean.astype(np.float64) ** 2, 0)).astype(np.float32)

    def get_raw_image(self, idx):
        """Scan at idx without normalization, channel dimension or transform."""
        return utils.load_nifti(self.filenames[idx], mask=self.mask)


def build_datasets(df, patients_train, patients_test, print_stats=True, normalize=True, num_sample=200):
    """Train and test datasets from a patient-wise split. Normalization statistics are fitted on
    the training patients only and copied to the test set, so no test information leaks in."""
    df_train = df[df['PTID'].isin(patients_train)]
    df_test = df[df['PTID'].isin(patients_test)]
    if print_stats:
        print_df_stats(df, df_train, df_test)

    mask = get_mask()
    train = ADNIDataset(df_train['filepath'], (df_train['DX'] == 'Dementia').astype(int), mask=mask)
    test = ADNIDataset(df_test['filepath'], (df_test['DX'] == 'Dementia').astype(int), mask=mask)

    if normalize:
        print('Fitting normalization on the training set:')
        train.fit_normalization(num_sample, show_progress=True)
        test.mean, test.std = train.mean, train.std
    else:
        print('Dataset is not normalized; this can strongly reduce performance')
    return train, test


def build_loaders(train_dataset, test_dataset, batch_size=5, num_workers=0):
    """Data loaders. num_workers=0 avoids the multiprocessing hangs common in notebooks on macOS."""
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader
