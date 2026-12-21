# Copyright (c) 2018, Johannes Rieke
# Copyright (c) 2026, Omar Shazley (modifications and extensions)
# BSD 2-Clause License, see LICENSE.
"""Heatmap (relevance map) methods for CNN classifiers on 2D images and 3D MRI volumes,
plus tools to evaluate the heatmaps: deletion curves, randomization sanity checks
and agreement between methods.

All methods take a single image without batch dimension, channels first:
(C, H, W) for photos or (1, X, Y, Z) for MRI. They run on whatever device the model is on.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from tqdm.auto import tqdm

from utils import resize_image


# --------------------------------- Helpers ----------------------------------

def _device(model):
    return next(model.parameters()).device


def _as_batch(model, image_tensor, requires_grad=False):
    """Convert an image to a float tensor on the model's device with a batch dimension."""
    x = torch.as_tensor(np.asarray(image_tensor) if not torch.is_tensor(image_tensor) else image_tensor,
                        dtype=torch.float32)
    x = x.detach().clone().to(_device(model))[None]
    x.requires_grad_(requires_grad)
    return x


def _scores(model, x, apply_softmax):
    out = model(x)
    return F.softmax(out, dim=1) if apply_softmax else out


@torch.no_grad()
def predict(model, image_tensor, apply_softmax=True):
    """Return the class probabilities (or raw scores) for one image as a numpy array."""
    model.eval()
    return _scores(model, _as_batch(model, image_tensor), apply_softmax)[0].cpu().numpy()


def _target(model, image_tensor, target_class, apply_softmax=True):
    if target_class is not None:
        return int(target_class)
    return int(predict(model, image_tensor, apply_softmax).argmax())


def _postprocess(relevance_map, postprocess):
    if postprocess == 'abs':        # Simonyan et al. 2014
        return np.abs(relevance_map)
    if postprocess == 'square':     # Montavon et al. 2018
        return relevance_map ** 2
    if postprocess is None:
        return relevance_map
    raise ValueError("postprocess must be None, 'abs' or 'square'")


def reduce_channels(relevance_map, how='max'):
    """Collapse the channel axis of a (C, ...) heatmap, e.g. RGB gradients to one 2D map."""
    relevance_map = np.asarray(relevance_map)
    if how == 'max':
        return relevance_map.max(0)
    if how == 'sum':
        return relevance_map.sum(0)
    raise ValueError("how must be 'max' or 'sum'")


# ------------------------ Gradient-based methods ----------------------------

def _input_gradient(model, x, target_class, apply_softmax):
    """Gradient of the target score with respect to a batch of inputs x."""
    x = x.detach().requires_grad_(True)
    scores = _scores(model, x, apply_softmax)[:, target_class]
    grad, = torch.autograd.grad(scores.sum(), x)
    return grad


def sensitivity_analysis(model, image_tensor, target_class=None, postprocess='abs',
                         apply_softmax=True, verbose=False):
    """Sensitivity analysis via backpropagation (Simonyan et al. 2014)."""
    model.eval()
    target_class = _target(model, image_tensor, target_class, apply_softmax)
    if verbose:
        print('Target class:', target_class)
    grad = _input_gradient(model, _as_batch(model, image_tensor), target_class, apply_softmax)
    return _postprocess(grad[0].cpu().numpy(), postprocess)


class _GuidedReLU(torch.autograd.Function):
    """ReLU whose backward pass only lets positive gradients through positive inputs."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        return grad_output.clamp(min=0) * (x > 0).to(grad_output.dtype)


def guided_backprop(model, image_tensor, target_class=None, postprocess='abs',
                    apply_softmax=True, verbose=False):
    """Guided backpropagation (Springenberg et al. 2015).

    Every nn.ReLU module anywhere in the model (including nested ones such as
    VGG's model.features, in-place ReLUs and ReLU instances reused across layers)
    is temporarily swapped for a guided ReLU. Models that call F.relu directly
    cannot be guided; a warning is raised in that case.
    """
    relus = [m for m in model.modules() if isinstance(m, nn.ReLU)]
    if not relus:
        raise ValueError('No nn.ReLU modules found; guided backprop would equal plain backprop.')
    if verbose:
        print(f'Guiding {len(relus)} ReLU module(s)')
    for m in relus:
        m.forward = _GuidedReLU.apply
    try:
        return sensitivity_analysis(model, image_tensor, target_class, postprocess, apply_softmax, verbose)
    finally:
        for m in relus:
            del m.forward  # restore the class's original forward


def smoothgrad(model, image_tensor, target_class=None, n_samples=25, noise_level=0.15,
               postprocess='abs', apply_softmax=True, batch_size=8, seed=0):
    """SmoothGrad (Smilkov et al. 2017): average gradients over noisy copies of the image.
    noise_level is the noise standard deviation as a fraction of the image's value range."""
    model.eval()
    target_class = _target(model, image_tensor, target_class, apply_softmax)
    x = _as_batch(model, image_tensor)
    sigma = noise_level * (x.max() - x.min()).item()
    gen = torch.Generator(device='cpu').manual_seed(seed)
    total = torch.zeros_like(x[0])
    done = 0
    while done < n_samples:
        b = min(batch_size, n_samples - done)
        noise = torch.randn((b,) + tuple(x.shape[1:]), generator=gen).to(x.device) * sigma
        grad = _input_gradient(model, x.repeat(b, *[1] * (x.dim() - 1)) + noise, target_class, apply_softmax)
        g = grad.cpu().numpy()
        g = _postprocess(g, postprocess)  # postprocess per sample, as in the paper's abs variant
        total += torch.as_tensor(g.sum(0), device=total.device)
        done += b
    return total.cpu().numpy() / n_samples


def integrated_gradients(model, image_tensor, target_class=None, baseline=None, steps=50,
                         postprocess='abs', apply_softmax=True, batch_size=10):
    """Integrated Gradients (Sundararajan et al. 2017) along a straight path from a
    baseline (default: all zeros, i.e. the dataset mean for normalized inputs) to the image."""
    model.eval()
    target_class = _target(model, image_tensor, target_class, apply_softmax)
    x = _as_batch(model, image_tensor)
    base = torch.zeros_like(x) if baseline is None else _as_batch(model, baseline)
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps  # midpoint rule
    total = torch.zeros_like(x[0])
    for i in range(0, steps, batch_size):
        a = alphas[i:i + batch_size].view(-1, *[1] * (x.dim() - 1))
        grad = _input_gradient(model, base + a * (x - base), target_class, apply_softmax)
        total += grad.sum(0)
    attribution = ((x - base)[0] * total / steps).cpu().numpy()
    return _postprocess(attribution, postprocess)


# ------------------------------ Occlusion -----------------------------------

@torch.no_grad()
def occlusion(model, image_tensor, target_class=None, size=50, stride=25, occlusion_value=0,
              apply_softmax=True, resize=True, batch_size=16, show_progress=False):
    """Occlusion (Zeiler & Fergus 2014): slide a patch over the image and record the drop in
    the target probability. Works for 2D (C, H, W) and 3D (C, X, Y, Z) inputs. Patches are
    evaluated in batches for speed."""
    model.eval()
    x = _as_batch(model, image_tensor)[0]
    target_class = _target(model, image_tensor, target_class, apply_softmax)
    base_prob = _scores(model, x[None], apply_softmax)[0, target_class].item()

    spatial = x.shape[1:]
    grids = [range(0, s, stride) for s in spatial]
    centers = np.stack(np.meshgrid(*grids, indexing='ij'), -1).reshape(-1, len(spatial))
    half = size // 2
    drops = np.zeros(len(centers))

    starts = range(0, len(centers), batch_size)
    for start in (tqdm(starts, desc='occlusion') if show_progress else starts):
        chunk = centers[start:start + batch_size]
        batch = x[None].repeat(len(chunk), *[1] * x.dim())
        for j, c in enumerate(chunk):
            sl = tuple(slice(max(ci - half, 0), min(ci + half, s)) for ci, s in zip(c, spatial))
            batch[(j, slice(None)) + sl] = occlusion_value
        probs = _scores(model, batch, apply_softmax)[:, target_class].cpu().numpy()
        drops[start:start + len(chunk)] = base_prob - probs

    relevance_map = np.maximum(drops.reshape([len(g) for g in grids]), 0)
    if resize:
        relevance_map = resize_image(relevance_map, tuple(spatial))
    return relevance_map


@torch.no_grad()
def area_occlusion(model, image_tensor, area_masks, target_class=None, occlusion_value=0,
                   apply_softmax=True, show_progress=False):
    """Brain area occlusion: occlude one atlas region at a time and assign the drop in target
    probability to every voxel of that region. area_masks: iterable of binary arrays with the
    image's spatial shape. Returns (relevance_map, drops) with one drop per area."""
    model.eval()
    x = _as_batch(model, image_tensor)[0]
    target_class = _target(model, image_tensor, target_class, apply_softmax)
    base_prob = _scores(model, x[None], apply_softmax)[0, target_class].item()

    relevance_map = torch.zeros(x.shape[1:], device=x.device)
    drops = []
    for area_mask in (tqdm(area_masks, desc='areas') if show_progress else area_masks):
        m = torch.as_tensor(np.asarray(area_mask), dtype=torch.bool, device=x.device)
        occluded = torch.where(m[None], torch.tensor(float(occlusion_value), device=x.device), x)
        drop = base_prob - _scores(model, occluded[None], apply_softmax)[0, target_class].item()
        relevance_map[m] = drop
        drops.append(drop)
    return np.maximum(relevance_map.cpu().numpy(), 0), np.array(drops)


# -------------------------------- Grad-CAM ----------------------------------

def all_children(model):
    """All submodules of the model, depth first."""
    return [m for m in model.modules() if m is not model]


def find_last_conv(model):
    for m in reversed(all_children(model)):
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return m
    raise ValueError('Could not find a conv layer automatically, please pass `layer`.')


def grad_cam(model, image_tensor, target_class=None, layer=None, resize=True, interpolation=1,
             apply_softmax=False, return_lowres=False):
    """Grad-CAM (Selvaraju et al. 2017).

    `layer` is the module whose output feature maps are used (default: the last conv layer).
    Gradients are taken from the tensor itself, so this works for modules that are reused,
    and for any layer, e.g. a BatchNorm or a block earlier in the network with a finer grid.
    Following the paper, the class score before softmax is used by default.
    """
    model.eval()
    layer = find_last_conv(model) if layer is None else layer
    store = {}

    def hook(module, inputs, output):
        store['maps'] = output
        output.retain_grad()

    handle = layer.register_forward_hook(hook)
    try:
        x = _as_batch(model, image_tensor)
        scores = _scores(model, x, apply_softmax)
        target_class = int(scores.argmax(1)) if target_class is None else int(target_class)
        model.zero_grad()
        scores[0, target_class].backward()
        maps, grads = store['maps'][0].detach(), store['maps'].grad[0]
    finally:
        handle.remove()

    weights = grads.mean(dim=tuple(range(1, grads.dim())), keepdim=True)
    cam = F.relu((weights * maps).sum(0)).cpu().numpy()
    lowres = cam.copy()
    if resize:
        cam = resize_image(cam, tuple(x.shape[2:]), interpolation=interpolation)
        cam = np.maximum(cam, 0)
    return (cam, lowres) if return_lowres else cam


# ------------------------- Averages over datasets ---------------------------

def average_over_dataset(interpretation_method, model, dataset, num_samples=None, seed=None,
                         show_progress=False, **kwargs):
    """Apply a method to each sample and average separately over AD (label 1) and NC (label 0)."""
    rng = np.random.default_rng(seed)
    idx = range(len(dataset)) if num_samples is None else rng.choice(len(dataset), num_samples, replace=False)
    sums, counts = {0: None, 1: None}, {0: 0, 1: 0}
    for i in (tqdm(idx) if show_progress else idx):
        image, label = dataset[i]
        label = int(label)
        rmap = interpretation_method(model, image, **kwargs)
        sums[label] = rmap.astype(np.float64) if sums[label] is None else sums[label] + rmap
        counts[label] += 1
    avg_ad = sums[1] / counts[1]
    avg_nc = sums[0] / counts[0]
    avg_all = (sums[1] + sums[0]) / (counts[1] + counts[0])
    return avg_ad, avg_nc, avg_all


# ------------------------ Comparing and testing heatmaps --------------------

def normalize_heatmap(arr):
    """Scale a heatmap to sum to 1 (a distribution of relevance)."""
    arr = np.asarray(arr, dtype=np.float64)
    s = arr.sum()
    return arr / s if s > 0 else arr


def heatmap_distance(a, b):
    """Euclidean distance between two heatmaps after normalizing each to sum 1."""
    a, b = normalize_heatmap(a).ravel(), normalize_heatmap(b).ravel()
    return float(np.sqrt(np.sum((a - b) ** 2)))


def heatmap_rank_correlation(a, b, mask=None):
    """Spearman rank correlation between two heatmaps (optionally only inside a mask)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if mask is not None:
        m = np.asarray(mask).ravel().astype(bool)
        a, b = a[m], b[m]
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')  # a constant map (e.g. all zeros) has no ranking to compare
    return float(stats.spearmanr(a, b).statistic)


def relevance_fraction(heatmap, region_mask):
    """Share of total relevance that falls inside a region (e.g. a watermark or the hippocampus)."""
    heatmap = np.clip(np.asarray(heatmap, dtype=np.float64), 0, None)
    total = heatmap.sum()
    return float(heatmap[np.asarray(region_mask, dtype=bool)].sum() / total) if total > 0 else 0.0


@torch.no_grad()
def deletion_curve(model, image_tensor, heatmap, target_class=None, steps=20, fill_value=0,
                   apply_softmax=True, batch_size=10, seed=None):
    """Deletion test (Petsiuk et al. 2018): remove the most relevant pixels first, in `steps`
    equal chunks, and track the target probability. A faster drop (smaller area under the
    curve) means the heatmap points at evidence the model really uses.

    heatmap: spatial map (H, W) or (X, Y, Z). If seed is given, pixels are removed in random
    order instead, which gives the baseline to compare methods against.
    fill_value: a number (e.g. 0, the dataset mean for normalized inputs) or an image with the
    same shape as image_tensor, e.g. a blurred copy, so removed pixels keep realistic statistics.
    Returns (fractions_removed, probabilities, area_under_curve).
    """
    model.eval()
    x = _as_batch(model, image_tensor)[0]
    target_class = _target(model, image_tensor, target_class, apply_softmax)
    if np.isscalar(fill_value):
        fill = torch.full_like(x, float(fill_value))
    else:
        fill = _as_batch(model, fill_value)[0]
    flat = np.asarray(heatmap, dtype=np.float64).ravel()
    if seed is None:
        order = np.argsort(-flat, kind='stable')
    else:
        order = np.random.default_rng(seed).permutation(flat.size)
    order = torch.as_tensor(order, device=x.device)

    n = flat.size
    fractions = np.linspace(0, 1, steps + 1)
    probs = []
    for start in range(0, len(fractions), batch_size):
        fs = fractions[start:start + batch_size]
        batch = x[None].repeat(len(fs), *[1] * x.dim())
        for j, f in enumerate(fs):
            k = int(round(f * n))
            if k:
                keep = torch.ones(n, dtype=torch.bool, device=x.device)
                keep[order[:k]] = False
                batch[j] = torch.where(keep.view(x.shape[1:])[None], batch[j], fill)
        probs.append(_scores(model, batch, apply_softmax)[:, target_class].cpu().numpy())
    probs = np.concatenate(probs)
    return fractions, probs, float(np.trapezoid(probs, fractions))


def randomize_layers(model, n_top_layers=None, seed=0):
    """Model randomization sanity check (Adebayo et al. 2018). Returns a copy of the model
    whose last `n_top_layers` layers with weights (all of them if None) are re-initialized.
    A trustworthy heatmap method should give clearly different maps on the randomized model."""
    torch.manual_seed(seed)
    rand = copy.deepcopy(model)
    layers = [m for m in rand.modules() if hasattr(m, 'reset_parameters') and
              any(p.requires_grad for p in m.parameters(recurse=False))]
    for m in (layers if n_top_layers is None else layers[-n_top_layers:]):
        m.reset_parameters()
    rand.eval()
    return rand