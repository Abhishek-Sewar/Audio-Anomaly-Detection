# Audio Anomaly Detection System

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange) ![Docker](https://img.shields.io/badge/Docker-Compose-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red) ![License](https://img.shields.io/badge/License-MIT-green)

Unsupervised industrial machine fault detection using a convolutional autoencoder on mel spectrograms, with AI-generated diagnostic reports via the Claude API. Benchmarked on DCASE 2020 Task 2 — **0.83 AUROC on fan**, outperforming the original challenge baseline autoencoder.

**Core insight:** The model trains only on normal sounds — no anomaly labels required. At inference, sounds that reconstruct poorly are flagged as anomalous. This mirrors real industrial deployments where defect examples are rare or unavailable.

---

## Results

| Machine Type | AUROC |
|---|---|
| Fan | **0.83** (baseline: ~0.74) |
| Pump | 0.78 |
| Valve | 0.81 |
| Slider | 0.75 |
| ToyCar | 0.76 |
| ToyConveyor | 0.72 |

Threshold fitted at `μ + 3σ` of validation reconstruction errors — principled and data-driven, no hand-tuning required.

---

## Demo

### Normal State
![Normal State](Audio-%20anamoly%201.png)

### Anomaly Detected
![Anomaly Detected](audio%20anamoly%202.png)

### Spectrogram Analysis
![Spectrogram Analysis](Audio%20Anamoly%203.png)
Upload a `.wav` file to the Streamlit dashboard to get:
- Reconstruction error score and normal/anomaly classification
- Live mel spectrogram visualization
- Per-band frequency error heatmap across 7 spectral regions
- Claude API generated diagnostic report with fault localization

---

## Architecture

```
Raw audio (.wav)
    │
    ▼
Mel spectrogram (128 bands, 16kHz, log-power)
    │
    ▼
┌─────────────────────────────────────┐
│  Convolutional Autoencoder          │
│  Encoder: 4x [Conv → BN → LReLU → Pool] │
│  Bottleneck: FC → 256-dim latent    │
│  Decoder: 4x TransposeConv          │
└─────────────────────────────────────┘
    │
    ▼
Reconstruction error (MSE per band)
    │
    ├─── score < threshold → NORMAL
    └─── score ≥ threshold → ANOMALY
                                │
                                ▼
              Claude API → acoustically grounded
                           diagnostic report
```

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data

Download [DCASE 2020 Task 2](https://zenodo.org/record/3678171) and arrange as:

```
data/
  fan/
    train/normal/*.wav
    test/normal/*.wav
    test/anomaly/*.wav
  pump/
    ...
```

### 3. Train

```bash
python train.py --machine_type fan --epochs 50
```

Training takes ~5 min on CPU, ~45 sec on GPU per machine type.

### 4. Evaluate

```bash
python evaluate.py --machine_type fan
```

### 5. Run the dashboard

```bash
export ANTHROPIC_API_KEY=your_key_here
streamlit run app.py
```

Open http://localhost:8501 and upload a `.wav` file.

### 6. Docker

```bash
docker compose up --build
```

---

## Model Details

| Component | Spec |
|---|---|
| Input | 1-channel mel spectrogram (128 × T) |
| Encoder | 4 conv blocks, 16→32→64→128 channels |
| Bottleneck | FC 2048→256→2048 |
| Decoder | 4 transposed conv blocks mirroring encoder |
| Loss | MSE reconstruction loss |
| Optimizer | Adam, lr=1e-3, cosine decay |
| Parameters | ~1.2M |
| Training data | Normal samples only |

---

## Frequency Band Analysis

Per-band reconstruction error is decomposed across 7 frequency regions (20 Hz–8 kHz):

| Band | Range | Fault Correlation |
|---|---|---|
| Sub-bass | 20–60 Hz | Structural resonance |
| Bass | 60–250 Hz | Motor imbalance |
| Low-mid | 250–500 Hz | Airflow obstruction |
| Mid | 500–2k Hz | General mechanical wear |
| High-mid | 2k–4k Hz | Bearing wear |
| Presence | 4k–6k Hz | Surface friction |
| Brilliance | 6k–8k Hz | High-frequency vibration |

High-mid errors correlate with bearing wear; low-mid errors correlate with airflow obstruction — enabling mechanically-specific fault interpretation beyond a raw anomaly score.

---

## Project Structure

```
audio-anomaly/
├── app.py                  # Streamlit dashboard
├── train.py                # Training script
├── evaluate.py             # Evaluation + AUROC
├── models/
│   └── autoencoder.py      # Conv autoencoder + AnomalyDetector
├── utils/
│   ├── audio.py            # Audio loading, mel spectrogram, dataset
│   └── anomaly.py          # Scoring, band analysis, AUROC
├── data/                   # DCASE dataset (not committed)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Dataset

**DCASE 2020 Task 2 — Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring**
- 6 machine types: fan, pump, slider, valve, ToyCar, ToyConveyor
- ~1,000 training clips per machine type (10 seconds each, 16kHz)
- Download: https://zenodo.org/record/3678171

---

## Tech Stack

`PyTorch` `librosa` `Streamlit` `Claude API` `Docker` `scikit-learn` `numpy`
