# Copyright (c) 2018, Johannes Rieke
# Copyright (c) 2026, Omar Shazley (modifications and extensions)
# BSD 2-Clause License, see LICENSE.
"""Loading, plotting and resizing helpers for 3D MRI volumes and 2D heatmaps."""

import json

import matplotlib as mpl
import matplotlib.animation
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage


# ----------------------------- Training history -----------------------------

def save_history(filename, history):
    """Save a training history dict (lists of per-epoch values) to JSON."""
    with open(filename, 'w') as f:
        json.dump(history, f)


def load_history(filename):
    """Load a training history dict from JSON."""
    with open(filename) as f:
        return json.load(f)


def plot_learning_curve(history):
    """Plot loss and accuracy per epoch from a history dict with keys
    'loss', 'acc' and optionally 'val_loss', 'val_acc'."""
    fig, axes = plt.subplots(2, sharex=True, figsize=(10, 7))
    epochs = range(1, len(history['loss']) + 1)

    axes[0].plot(epochs, history['loss'], 'b-', label='Train')
    if 'val_loss' in history:
        axes[0].plot(epochs, history['val_loss'], 'b--', label='Validation')
    axes[0].set_ylabel('Loss')
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history['acc'], 'r-', label='Train')
    if 'val_acc' in history:
        axes[1].plot(epochs, history['val_acc'], 'r--', label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    return fig


# ------------------------------- NIfTI files --------------------------------

def load_nifti(file_path, mask=None, z_factor=None, remove_nan=True):
    """Load a 3D array from a NIfTI file."""
    img = nib.load(file_path)
    struct_arr = np.asarray(img.get_fdata(), dtype=np.float32)

    if remove_nan:
        struct_arr = np.nan_to_num(struct_arr)
    if mask is not None:
        struct_arr = struct_arr * mask
    if z_factor is not None:
        struct_arr = np.around(ndimage.zoom(struct_arr, z_factor), 0)
    return struct_arr


def save_nifti(file_path, struct_arr):
    """Save a 3D array to a NIfTI file."""
    img = nib.Nifti1Image(np.asarray(struct_arr), np.eye(4))
    nib.save(img, file_path)


# --------------------------------- Plotting ---------------------------------

# Transparent-to-red colormap used for heatmap overlays.
_cmap = np.zeros((256, 4))
_cmap[:, 0] = 0.8
_cmap[:, -1] = np.linspace(0, 1, 256)
alpha_to_red_cmap = mpl.colors.ListedColormap(_cmap)

_cmap = np.zeros((256, 4))
_cmap[:, 0] = 0.8
_cmap[:, -1] = np.linspace(1, 0, 256)
red_to_alpha_cmap = mpl.colors.ListedColormap(_cmap)


def plot_slices(struct_arr, num_slices=7, cmap='gray', vmin=None, vmax=None, overlay=None,
                overlay_cmap=alpha_to_red_cmap, overlay_vmin=None, overlay_vmax=None):
    """Plot equally spaced slices of a 3D image (and an optional overlay) along every axis."""
    struct_arr = np.asarray(struct_arr)
    vmin = struct_arr.min() if vmin is None else vmin
    vmax = struct_arr.max() if vmax is None else vmax
    if overlay is not None:
        overlay = np.asarray(overlay)
        overlay_vmin = overlay.min() if overlay_vmin is None else overlay_vmin
        overlay_vmax = overlay.max() if overlay_vmax is None else overlay_vmax

    fig, axes = plt.subplots(3, num_slices, figsize=(15, 6))
    intervals = np.asarray(struct_arr.shape) / num_slices

    for axis, axis_label in zip([0, 1, 2], ['x', 'y', 'z']):
        for i, ax in enumerate(axes[axis]):
            i_slice = int(np.round(intervals[axis] / 2 + i * intervals[axis]))
            ax.axis('off')
            ax.imshow(ndimage.rotate(np.take(struct_arr, i_slice, axis=axis), 90),
                      vmin=vmin, vmax=vmax, cmap=cmap)
            ax.text(0.03, 0.97, f'{axis_label}={i_slice}', color='white',
                    ha='left', va='top', transform=ax.transAxes)
            if overlay is not None:
                ax.imshow(ndimage.rotate(np.take(overlay, i_slice, axis=axis), 90),
                          cmap=overlay_cmap, vmin=overlay_vmin, vmax=overlay_vmax)
    return fig


def animate_slices(struct_arr, overlay=None, axis=0, reverse_direction=False, interval=40,
                   vmin=None, vmax=None, overlay_vmin=None, overlay_vmax=None):
    """Create a matplotlib animation that moves through a 3D image along one axis."""
    vmin = struct_arr.min() if vmin is None else vmin
    vmax = struct_arr.max() if vmax is None else vmax
    if overlay is not None:
        overlay_vmin = overlay.min() if overlay_vmin is None else overlay_vmin
        overlay_vmax = overlay.max() if overlay_vmax is None else overlay_vmax

    fig, ax = plt.subplots()
    axis_label = ['x', 'y', 'z'][axis]
    im = ax.imshow(np.take(struct_arr, 0, axis=axis), vmin=vmin, vmax=vmax, cmap='gray', animated=True)
    if overlay is not None:
        im_overlay = ax.imshow(np.take(overlay, 0, axis=axis), vmin=overlay_vmin, vmax=overlay_vmax,
                               cmap=alpha_to_red_cmap, animated=True)
    text = ax.text(0.03, 0.97, f'{axis_label}=0', color='white', ha='left', va='top',
                   transform=ax.transAxes)
    ax.axis('off')

    def update(i):
        im.set_array(np.take(struct_arr, i, axis=axis))
        if overlay is not None:
            im_overlay.set_array(np.take(overlay, i, axis=axis))
        text.set_text(f'{axis_label}={i}')
        return im, text

    n = struct_arr.shape[axis]
    frames = np.arange(n - 1, 0, -1) if reverse_direction else np.arange(0, n)
    return mpl.animation.FuncAnimation(fig, update, frames=frames, interval=interval, blit=True)


# -------------------------------- Resizing ----------------------------------

def resize_image(img, size, interpolation=0):
    """Resize img to size. Interpolation order 0 (nearest neighbor, keeps labels whole) to 5."""
    zoom_factors = np.asarray(size) / np.asarray(img.shape)
    return ndimage.zoom(img, zoom_factors, order=interpolation)