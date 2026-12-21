# Copyright (c) 2018, Johannes Rieke
# Copyright (c) 2026, Omar Shazley (modifications and extensions)
# BSD 2-Clause License, see LICENSE.
"""3D CNN models for Alzheimer's vs. control classification, plus a plain PyTorch
training loop and evaluation (replaces the unmaintained torchsample trainer)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm


# -------------------------------- Models ------------------------------------

def _norm3d(kind, channels):
    if kind == 'batch':
        return nn.BatchNorm3d(channels)
    if kind == 'group':
        return nn.GroupNorm(4, channels)  # same in training and testing, works at any batch size
    raise ValueError("norm must be 'batch' or 'group'")


class ClassificationModel3D(nn.Module):
    """4 conv blocks (conv, normalization, ReLU, max pool) and 3 dense layers, 2 output classes.
    Expects input of shape (batch, 1, 193, 229, 193).

    norm='batch' is the original design (batch normalization, trained with batches of 5 on a GPU).
    norm='group' uses group normalization, which stays stable with the batches of 2 that fit in
    memory on a laptop; batch normalization with 2 volumes per batch behaves very differently in
    training and testing."""

    def __init__(self, dropout=0, dropout2=0, norm='batch'):
        super().__init__()
        self.Conv_1 = nn.Conv3d(1, 8, 3)
        self.Conv_1_bn = _norm3d(norm, 8)
        self.Conv_2 = nn.Conv3d(8, 16, 3)
        self.Conv_2_bn = _norm3d(norm, 16)
        self.Conv_3 = nn.Conv3d(16, 32, 3)
        self.Conv_3_bn = _norm3d(norm, 32)
        self.Conv_4 = nn.Conv3d(32, 64, 3)
        self.Conv_4_bn = _norm3d(norm, 64)
        self.dense_1 = nn.Linear(5120, 128)
        self.dense_2 = nn.Linear(128, 64)
        self.dense_3 = nn.Linear(64, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout2)

    def forward(self, x):
        x = self.relu(self.Conv_1_bn(self.Conv_1(x)))
        x = F.max_pool3d(x, 2)
        x = self.relu(self.Conv_2_bn(self.Conv_2(x)))
        x = F.max_pool3d(x, 3)
        x = self.relu(self.Conv_3_bn(self.Conv_3(x)))
        x = F.max_pool3d(x, 2)
        x = self.relu(self.Conv_4_bn(self.Conv_4(x)))
        x = F.max_pool3d(x, 3)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.relu(self.dense_1(x))
        x = self.dropout2(x)
        x = self.relu(self.dense_2(x))
        return self.dense_3(x)  # logits; softmax is applied in the loss and at prediction time


class KorolevModel(nn.Module):
    """Deeper VGG-style 3D CNN (Korolev et al. 2017), kept for comparison. One output logit."""

    def __init__(self):
        super().__init__()
        r = lambda: nn.ReLU()
        self.conv = nn.Sequential(
            nn.Conv3d(1, 8, 3), r(), nn.Conv3d(8, 8, 3), r(), nn.BatchNorm3d(8), nn.MaxPool3d(2),
            nn.Conv3d(8, 16, 3), r(), nn.Conv3d(16, 16, 3), r(), nn.BatchNorm3d(16), nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3), r(), nn.Conv3d(32, 32, 3), r(), nn.Conv3d(32, 32, 3), r(),
            nn.BatchNorm3d(32), nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3), r(), nn.Conv3d(64, 64, 3), r(), nn.Conv3d(64, 64, 3), r(),
            nn.Conv3d(64, 64, 3), r(), nn.BatchNorm3d(64), nn.MaxPool3d(3),
        )
        self.fc = nn.Sequential(nn.Linear(2880, 128), r(), nn.Dropout(0.7),
                                nn.Linear(128, 64), r(), nn.Linear(64, 1))

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


# ------------------------------- Training -----------------------------------

def get_device():
    """Apple Silicon GPU (MPS) if available, then CUDA, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def build_model(dropout=0.8, dropout2=0, lr=1e-4, norm='batch', device=None, seed=0):
    """Model, optimizer and loss. The defaults are the settings of the original experiments."""
    torch.manual_seed(seed)
    device = device or get_device()
    net = ClassificationModel3D(dropout=dropout, dropout2=dropout2, norm=norm).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    return net, optimizer, loss_fn, device


@torch.no_grad()
def predict_proba(net, loader, device):
    """Probability of class 1 (Alzheimer's) and true labels for every sample in a loader."""
    net.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(F.softmax(net(x.to(device)), dim=1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def evaluate(net, loader, loss_fn, device):
    """Loss, accuracy and ROC AUC (computed from probabilities, not hard labels)."""
    net.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total_loss += loss_fn(net(x), y).item() * len(y)
            n += len(y)
    probs, labels = predict_proba(net, loader, device)
    acc = float(((probs >= 0.5).astype(int) == labels).mean())
    auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) == 2 else float('nan')
    return {'loss': total_loss / n, 'acc': acc, 'auc': auc}


def train_model(net, optimizer, loss_fn, train_loader, val_loader=None, num_epoch=20,
                device=None, show_progress=True):
    """Plain PyTorch training loop. Returns a history dict of per-epoch metrics."""
    device = device or next(net.parameters()).device
    history = {'loss': [], 'acc': []}
    if val_loader is not None:
        history.update({'val_loss': [], 'val_acc': [], 'val_auc': []})

    for epoch in range(1, num_epoch + 1):
        net.train()
        total_loss, correct, n = 0.0, 0, 0
        batches = tqdm(train_loader, desc=f'Epoch {epoch}/{num_epoch}', leave=False) if show_progress else train_loader
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = net(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        history['loss'].append(total_loss / n)
        history['acc'].append(correct / n)

        line = f'Epoch {epoch}: loss {history["loss"][-1]:.3f}, acc {history["acc"][-1]:.3f}'
        if val_loader is not None:
            m = evaluate(net, val_loader, loss_fn, device)
            history['val_loss'].append(m['loss'])
            history['val_acc'].append(m['acc'])
            history['val_auc'].append(m['auc'])
            line += f' | val loss {m["loss"]:.3f}, val acc {m["acc"]:.3f}, val AUC {m["auc"]:.3f}'
        print(line)
    return history


def calculate_roc_auc(net, loader, device):
    """ROC AUC from predicted probabilities."""
    probs, labels = predict_proba(net, loader, device)
    return float(roc_auc_score(labels, probs))


def save_model(net, path, mean=None, std=None):
    """Save weights together with the normalization statistics the model was trained with."""
    torch.save({'state_dict': net.state_dict(),
                'mean': None if mean is None else torch.as_tensor(mean),
                'std': None if std is None else torch.as_tensor(std)}, path)


def load_model(path, device=None, norm='batch'):
    """Load a ClassificationModel3D saved with save_model. Returns (net, mean, std)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location='cpu')
    net = ClassificationModel3D(norm=norm)
    net.load_state_dict(ckpt['state_dict'])
    net.to(device).eval()
    mean = None if ckpt.get('mean') is None else ckpt['mean'].numpy()
    std = None if ckpt.get('std') is None else ckpt['std'].numpy()
    return net, mean, std