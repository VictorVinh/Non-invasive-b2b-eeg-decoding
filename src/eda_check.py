"""
Data quality inspection and multi-channel waveform visualization for EEG CSV recordings.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_config():
    for candidate in ["configs/config.json", "../configs/config.json", "config.json"]:
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("Could not find configs/config.json")


def analyze_data_quality():
    cfg = load_config()
    label_map = cfg.get("label_map", {})

    all_files = []
    for d in cfg["data_paths"]:
        p = Path(d)
        if p.exists():
            all_files.extend(str(x) for x in p.glob("*.csv"))

    print(f"Found {len(all_files)} CSV files")
    label_counts = {}
    file_sizes = []

    for file_path in all_files[:100]:
        parts = Path(file_path).stem.split("_")
        raw_label = parts[1] if len(parts) >= 2 else "unknown"
        eng_label = label_map.get(raw_label, raw_label)
        label_counts[eng_label] = label_counts.get(eng_label, 0) + 1

        df = pd.read_csv(file_path, header=None)
        file_sizes.append(df.shape)

    print("\n=== LABEL DISTRIBUTION ===")
    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count} files")

    if file_sizes:
        print(f"\nAverage file shape: {np.mean(file_sizes, axis=0)}")

    visualize_sample_patterns(all_files, label_map)


def visualize_sample_patterns(file_paths, label_map):
    if not file_paths:
        print("No sample files available to plot.")
        return

    sample_files = file_paths[: min(4, len(file_paths))]
    fig, axes = plt.subplots(len(sample_files), 1, figsize=(12, 2.8 * len(sample_files)))
    if len(sample_files) == 1:
        axes = [axes]

    for idx, fpath in enumerate(sample_files):
        data = pd.read_csv(fpath, header=None).values
        if data.shape[0] < data.shape[1]:
            data = data.T
        if data.shape[1] > 1 and np.all(np.diff(data[:, 0]) > 0):
            data = data[:, 1:]

        parts = Path(fpath).stem.split("_")
        lbl = label_map.get(parts[1], parts[1]) if len(parts) >= 2 else Path(fpath).stem

        for ch in range(min(5, data.shape[1])):
            sig = data[:256, ch]
            sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)
            axes[idx].plot(sig + ch * 3, linewidth=1, alpha=0.8)
        axes[idx].set_title(f"Normalized EEG Channels — Class: {lbl} ({Path(fpath).name})")

    Path("docs/images").mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig("docs/images/data_quality_visualization.png", dpi=150)
    plt.close()
    print("Saved waveform plot to docs/images/data_quality_visualization.png")


if __name__ == "__main__":
    analyze_data_quality()