"""
Non-Invasive Brain-to-Brain (B2B) Semantic EEG Decoding Pipeline
Combines ICA/Kurtosis artifact removal, Hjorth & spectral feature extraction,
and a hybrid EEGNetPlus + EEGTransformer ensemble with file-level Stratified K-Fold CV.
"""

import json
import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, iirnotch, welch
from scipy.stats import entropy, kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, RobustScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

warnings.filterwarnings("ignore")

TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))


def load_config():
    for candidate in ["configs/config.json", "../configs/config.json", "config.json"]:
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("Could not find configs/config.json")


CFG = load_config()
OUTPUT_DIR = CFG.get("output_dir", "./artifacts_ultimate")
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================== Signal Preprocessing ==================
class UltimateEEGPreprocessor:
    """Artifact removal and multi-domain EEG feature extraction."""

    def __init__(self, fs=256, n_components=100):
        self.fs = fs
        self.scaler = RobustScaler()
        self.pca = PCA(n_components=n_components, whiten=True)
        self.feature_selector = SelectKBest(f_classif, k=300)

    def remove_artifacts_ica(self, signal):
        signal_centered = signal - np.mean(signal, axis=0)
        cov_matrix = np.cov(signal_centered.T)
        eig_vals, eig_vecs = np.linalg.eigh(cov_matrix)

        idx = np.argsort(eig_vals)[::-1]
        eig_vecs = eig_vecs[:, idx]

        ica_signal = np.dot(signal_centered, eig_vecs)
        kurtosis_vals = kurtosis(ica_signal, axis=0)
        threshold = np.percentile(kurtosis_vals, 90)
        ica_signal[:, kurtosis_vals > threshold] = 0

        reconstructed = np.dot(ica_signal, eig_vecs.T)
        return reconstructed + np.mean(signal, axis=0)

    def preprocess_signal(self, signal):
        signal = signal - np.mean(signal, axis=0)
        signal = self.remove_artifacts_ica(signal)

        for freq in [50, 60, 100, 150]:
            if freq < self.fs / 2:
                w0 = freq / (self.fs / 2.0)
                b, a = iirnotch(w0, Q=30.0)
                signal = filtfilt(b, a, signal, axis=0)

        nyquist = self.fs / 2.0
        b, a = butter(4, [1.0 / nyquist, 40.0 / nyquist], btype="band")
        signal = filtfilt(b, a, signal, axis=0)

        iqr = np.percentile(signal, 75, axis=0) - np.percentile(signal, 25, axis=0)
        signal = (signal - np.median(signal, axis=0)) / (iqr + 1e-8)
        return signal

    def extract_comprehensive_features(self, signal):
        features = []
        bands = {
            "delta": (1, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "gamma": (30, 40),
        }

        for ch in range(signal.shape[1]):
            ch_signal = signal[:, ch]
            ch_features = [
                np.mean(ch_signal),
                np.std(ch_signal),
                np.var(ch_signal),
                skew(ch_signal),
                kurtosis(ch_signal),
                np.median(ch_signal),
                np.percentile(ch_signal, 25),
                np.percentile(ch_signal, 75),
                np.max(ch_signal) - np.min(ch_signal),
                np.mean(np.abs(ch_signal)),
                np.mean(np.square(ch_signal)),
            ]

            diff1 = np.diff(ch_signal)
            activity = np.var(ch_signal)
            mobility = np.sqrt(np.var(diff1) / activity) if activity > 0 else 0.0
            if len(diff1) > 1:
                diff2 = np.diff(diff1)
                complexity = (
                    np.sqrt(np.var(diff2) / np.var(diff1)) / mobility
                    if mobility > 0 and np.var(diff1) > 0
                    else 0.0
                )
            else:
                complexity = 0.0
            ch_features.extend([activity, mobility, complexity])

            zero_crossings = np.sum(np.diff(np.sign(ch_signal)) != 0)
            ch_features.append(zero_crossings / len(ch_signal))

            freqs, psd = welch(ch_signal, fs=self.fs, nperseg=min(256, len(ch_signal)))
            for low, high in bands.values():
                band_mask = (freqs >= low) & (freqs <= high)
                band_power = TRAPZ(psd[band_mask], freqs[band_mask]) if np.any(band_mask) else 0.0
                ch_features.append(band_power)

            total_power = np.sum(psd)
            if total_power > 0:
                psd_norm = psd / total_power
                spectral_entropy = entropy(psd_norm)
                cum_power = np.cumsum(psd)
                spectral_edge = freqs[np.where(cum_power >= 0.95 * total_power)[0][0]]
                peak_freq = freqs[np.argmax(psd)]
                mean_freq = np.sum(freqs * psd) / total_power
                median_freq = freqs[np.where(cum_power >= total_power / 2)[0][0]]
                ch_features.extend(
                    [spectral_entropy, spectral_edge, peak_freq, mean_freq, median_freq]
                )

            features.extend(ch_features)

        return np.array(features, dtype=np.float32)


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def mixup_criterion(pred, y_a, y_b, lam, criterion):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ================== Model Architectures ==================
class EEGNetPlus(nn.Module):
    """Depthwise-separable CNN with feature-level channel attention."""

    def __init__(self, n_channels, n_samples, n_classes, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, (1, 64), padding=(0, 32))
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, (n_channels, 1), groups=16)
        self.bn2 = nn.BatchNorm2d(32)
        self.elu = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout)

        self.conv3 = nn.Conv2d(32, 32, (1, 16), padding=(0, 8), groups=32)
        self.conv4 = nn.Conv2d(32, 64, (1, 1))
        self.bn3 = nn.BatchNorm2d(64)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout)

        self.output_size = 64 * (n_samples // 32)
        self.attention = nn.Sequential(
            nn.Linear(self.output_size, max(8, self.output_size // 4)),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(8, self.output_size // 4), self.output_size),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.output_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.dropout1(self.pool1(self.elu(self.bn2(self.conv2(self.bn1(self.conv1(x)))))))
        x = self.dropout2(self.pool2(self.elu(self.bn3(self.conv4(self.conv3(x))))))
        x = x.reshape(x.size(0), -1)
        x = x * self.attention(x)
        return self.classifier(x)


class EEGTransformer(nn.Module):
    """Temporal Transformer encoder for multi-channel EEG sequences."""

    def __init__(self, n_channels, n_samples, n_classes, d_model=64, nhead=4, num_layers=3, dropout=0.3):
        super().__init__()
        self.channel_embedding = nn.Linear(n_channels, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, n_samples, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model * n_samples, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = x.permute(0, 2, 1)  # [batch, time, channels]
        x = self.channel_embedding(x) + self.pos_encoding
        x = self.transformer(x)
        x = x.reshape(batch_size, -1)
        return self.classifier(x)


class EEGEnsemble(nn.Module):
    """Hybrid ensemble fusing spatial-spectral CNN and temporal Transformer logits."""

    def __init__(self, n_channels, n_samples, n_classes):
        super().__init__()
        self.eegnet = EEGNetPlus(n_channels, n_samples, n_classes)
        self.transformer = EEGTransformer(n_channels, n_samples, n_classes)
        self.fusion = nn.Sequential(
            nn.Linear(n_classes * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        combined = torch.cat([self.eegnet(x), self.transformer(x)], dim=1)
        return self.fusion(combined)


# ================== Dataset & Training ==================
class UltimateEEGDataset(Dataset):
    def __init__(self, file_paths, label_map, cfg, has_labels=True):
        self.cfg = cfg
        self.window_size = cfg["window_size"]
        self.step = cfg.get("step_size", self.window_size // 4)
        self.fs = cfg["fs"]
        self.file_paths = file_paths
        self.label_map = label_map
        self.has_labels = has_labels

        self.preprocessor = UltimateEEGPreprocessor(fs=self.fs)
        self.data = []
        self.labels = []
        self.features = []
        self.file_indices = []
        self._build_dataset()

    def _extract_label_from_filename(self, path):
        parts = Path(path).stem.split("_")
        return parts[1] if len(parts) >= 2 else None

    def _build_dataset(self):
        valid_files = 0
        for i, p in enumerate(sorted(self.file_paths)):
            try:
                arr = pd.read_csv(p, header=None).values
                if arr.shape[0] < arr.shape[1]:
                    arr = arr.T

                if arr.shape[1] > 1 and np.all(np.diff(arr[:, 0]) > 0):
                    arr = arr[:, 1:]

                if arr.ndim != 2 or arr.shape[1] < 1:
                    continue
                if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
                    continue

                arr = self.preprocessor.preprocess_signal(arr)
                if np.max(np.abs(arr)) > 100 or np.var(arr) < 1e-10:
                    continue

                valid_files += 1
                for start in range(0, arr.shape[0] - self.window_size + 1, self.step):
                    window = arr[start : start + self.window_size]
                    self.data.append(window)
                    self.features.append(self.preprocessor.extract_comprehensive_features(window))
                    self.file_indices.append(i)

                    if self.has_labels:
                        raw_lbl = self._extract_label_from_filename(p)
                        self.labels.append(self.label_map.get(raw_lbl, raw_lbl))
            except Exception as e:
                print(f"[WARN] Skipping {p}: {e}")

        print(f"Processed {valid_files}/{len(self.file_paths)} files -> {len(self.data)} windows")
        if len(self.data) == 0:
            raise RuntimeError("No valid EEG windows created. Check data paths in configs/config.json.")

        self.features = np.array(self.features)
        good_mask = np.var(self.features, axis=0) > 1e-10
        self.features = self.preprocessor.scaler.fit_transform(self.features[:, good_mask])

        if self.features.shape[1] > 100 and self.features.shape[0] > 100:
            self.features = self.preprocessor.pca.fit_transform(self.features)

        if self.has_labels:
            self.le = LabelEncoder()
            self.labels_encoded = self.le.fit_transform(self.labels)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        window = self.data[idx].astype(np.float32)
        window = (window - np.mean(window, axis=0)) / (np.std(window, axis=0) + 1e-8)
        x = torch.from_numpy(window).permute(1, 0).float()

        if self.has_labels and np.random.rand() < 0.5:
            if np.random.rand() < 0.3:
                x += torch.randn_like(x) * 0.05
            if np.random.rand() < 0.3:
                x *= torch.FloatTensor(1).uniform_(0.8, 1.2)
            if np.random.rand() < 0.3:
                x = torch.roll(x, np.random.randint(-10, 10), dims=1)

        if self.has_labels:
            return x, torch.tensor(self.labels_encoded[idx], dtype=torch.long), self.file_indices[idx]
        return x, -1, self.file_indices[idx]


def train_epoch(model, loader, optimizer, criterion, use_mixup=True):
    model.train()
    total_loss, correct, total = 0.0, 0.0, 0

    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if use_mixup and np.random.rand() < 0.5:
            x, y_a, y_b, lam = mixup_data(x, y, alpha=0.2)
            outputs = model(x)
            loss = mixup_criterion(outputs, y_a, y_b, lam, criterion)
            _, predicted = outputs.max(1)
            correct += (
                lam * predicted.eq(y_a).sum().item()
                + (1 - lam) * predicted.eq(y_b).sum().item()
            )
        else:
            outputs = model(x)
            loss = criterion(outputs, y)
            _, predicted = outputs.max(1)
            correct += predicted.eq(y).sum().item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total += y.size(0)
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset), 100.0 * correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)

            total_loss += loss.item() * x.size(0)
            _, predicted = outputs.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    return total_loss / total, 100.0 * correct / total, all_preds, all_targets


def train_with_cross_validation():
    all_files = []
    for d in CFG["data_paths"]:
        p = Path(d)
        if p.exists():
            all_files.extend(str(x) for x in p.glob("*.csv"))

    print(f"Using device: {device} | Found {len(all_files)} CSV files")
    dataset = UltimateEEGDataset(all_files, CFG["label_map"], CFG, has_labels=True)

    n_channels = dataset.data[0].shape[1]
    n_samples = dataset.window_size
    n_classes = len(np.unique(dataset.labels_encoded))

    unique_files = np.unique(dataset.file_indices)
    file_labels = np.array(
        [
            np.bincount(
                dataset.labels_encoded[np.where(np.array(dataset.file_indices) == f_idx)[0]]
            ).argmax()
            for f_idx in unique_files
        ]
    )

    n_splits = min(CFG["n_folds"], len(unique_files))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(unique_files, file_labels)):
        print(f"\n=== Fold {fold + 1}/{n_splits} ===")
        train_files = set(unique_files[train_idx])
        val_files = set(unique_files[val_idx])

        train_win_idx = [i for i, f in enumerate(dataset.file_indices) if f in train_files]
        val_win_idx = [i for i, f in enumerate(dataset.file_indices) if f in val_files]

        class_counts = np.bincount(dataset.labels_encoded[train_win_idx], minlength=n_classes)
        class_weights = np.where(class_counts > 0, 1.0 / np.maximum(class_counts, 1), 0.0)
        sample_weights = class_weights[dataset.labels_encoded[train_win_idx]]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

        train_loader = DataLoader(
            Subset(dataset, train_win_idx), batch_size=CFG["batch_size"], sampler=sampler
        )
        val_loader = DataLoader(
            Subset(dataset, val_win_idx), batch_size=CFG["batch_size"], shuffle=False
        )

        model = EEGEnsemble(n_channels, n_samples, n_classes).to(device)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32).to(device),
            label_smoothing=CFG.get("label_smoothing", 0.1),
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"]
        )
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)

        best_val_acc, patience_counter = 0.0, 0
        best_state, best_preds, best_targets = None, [], []

        for epoch in range(1, CFG["epochs"] + 1):
            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, criterion, use_mixup=CFG.get("use_mixup", True)
            )
            val_loss, val_acc, val_preds, val_targets = evaluate(model, val_loader, criterion)
            scheduler.step(val_acc)

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_state = model.state_dict()
                best_preds, best_targets = val_preds, val_targets
            else:
                patience_counter += 1
                if patience_counter >= CFG["patience"]:
                    print(f"Early stopping at epoch {epoch}")
                    break

        print(f"Fold {fold + 1} Best Val Accuracy: {best_val_acc:.2f}%")
        fold_results.append(best_val_acc)

        fold_dir = Path(OUTPUT_DIR) / f"fold_{fold + 1}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, fold_dir / "best_model.pth")

        cm = confusion_matrix(best_targets, best_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=dataset.le.classes_,
            yticklabels=dataset.le.classes_,
        )
        plt.title(f"Fold {fold + 1} Confusion Matrix")
        plt.tight_layout()
        plt.savefig(fold_dir / "confusion_matrix.png")
        plt.close()

    print(f"\nMean CV Accuracy: {np.mean(fold_results):.2f}% ± {np.std(fold_results):.2f}%")
    joblib.dump(dataset.le, Path(OUTPUT_DIR) / "label_encoder.joblib")


if __name__ == "__main__":
    train_with_cross_validation()