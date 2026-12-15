# Non-Invasive Semantic Brain-to-Brain (B2B) EEG Decoding

An end-to-end neural signal processing and deep learning pipeline exploring non-invasive Brain-to-Brain communication—decoding imagined/mimed semantic word representations from multi-channel EEG/sEEG recordings and mapping decoded tokens to targeted neuromodulation protocols (TMS/tDCS).

![System Architecture](docs/images/B2B.png)

## 1. Research Progression & System Overview
Conventional Brain-Computer Interfaces rely heavily on binary motor-imagery commands. This project investigates a closed-loop semantic communication architecture developed across two phases:

* **Phase 1 — System Architecture & Baseline Verification (`docs/B2B_Project_Paper.pdf`):** Formulated the neuroscientific framework targeting cortical language and cognitive hubs—**Broca's area (F7)**, **Wernicke's area (T7)**, and **DLPFC (F3)**—compared TMS vs. tDCS modalities, and validated end-to-end decoding/encoding on baseline simulated sequences.
* **Phase 2 — Deep Learning Scaling & Inverse Mapping (`src/`):** Scaled semantic decoding across **23 lexical word classes** using a hybrid **EEGNetPlus + Temporal Transformer** ensemble (`src/train_ensemble.py`) paired with a rule-based **Text-to-Stimulation** protocol encoder (`src/stimulation_encoder.py`).

## 2. Signal Processing & Model Architecture
* **Artifact & Noise Suppression:** DC offset removal, ICA/PCA kurtosis-based component rejection (suppressing high-kurtosis ocular blinks and EMG bursts), multi-harmonic notch filtering (`50/60/100/150 Hz`), and 4th-order Butterworth bandpass filtering (`1–40 Hz`).
* **Multi-Domain Feature Extraction:** Time-domain statistics, **Hjorth parameters** (*Activity, Mobility, Complexity*), zero-crossing rate, and Welch Power Spectral Density (PSD) across `delta`, `theta`, `alpha`, `beta`, and `gamma` bands.
* **Leakage-Free Validation:** Stratified K-Fold cross-validation grouped strictly at the **recording-file level** so sliding windows from the same trial never leak between training and validation splits.

![Artifact Demonstration](docs/images/artifact_demonstration.png)

## 3. Experimental Diagnostics
Training dynamics and class-level decoding diagnostics from offline cross-validation experiments are archived in `docs/images/`:

| Training Convergence & Model Comparison | Class-Level Confusion Matrix |
| :---: | :---: |
| ![Training Comparison](docs/images/training_comparison.png) | ![Confusion Matrix](docs/images/confusion_matrix.png) |

## 4. Repository Structure
```text
non-invasive-b2b-eeg-decoding/
├── configs/
│   └── config.json                  # Filtering hyperparameters & 23-class semantic label map
├── data/
│   └── sample/                      # Lightweight sEEG CSV subset for pipeline verification
├── docs/
│   ├── B2B_Project_Paper.pdf        # Full scientific research report
│   ├── B2B-Abstract.pdf             # Project abstract
│   └── images/                      # Architecture diagrams & experimental plots
├── src/
│   ├── train_ensemble.py            # Preprocessing, feature extraction & EEGEnsemble CV training
│   ├── stimulation_encoder.py       # Text-to-Stimulation (TMS/tDCS) inverse mapping module
│   └── eda_check.py                 # Label distribution audit & normalized waveform visualizer
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. Quick Start
```bash
git clone [https://github.com/VictorVinh/non-invasive-b2b-eeg-decoding.git](https://github.com/VictorVinh/non-invasive-b2b-eeg-decoding.git)
cd non-invasive-b2b-eeg-decoding
pip install -r requirements.txt

# 1. Inspect sample EEG recordings and generate waveform plots
python src/eda_check.py

# 2. Run file-level cross-validation training
python src/train_ensemble.py

# 3. Test Text-to-Stimulation inverse protocol encoding
python src/stimulation_encoder.py
```

> **Note on Dataset:** `data/sample/` includes a lightweight subset of sEEG recordings (2 classes × 2 trials) for quick pipeline verification. Full multi-class recordings are archived externally on Google Drive and omitted from version control to keep the repository lightweight.

## 6. Limitations & Future Work
* **Offline Simulation Scope:** Current experiments evaluate offline decoding performance on public sEEG/EEG word-imagery datasets and simulated receiver stimulation protocols; closed-loop hardware validation with physical TMS/tDCS coils remains future work.
* **Sequence Decoding:** Extending discrete 23-word classification toward continuous phoneme and sentence decoding for assistive communication in Locked-in Syndrome.