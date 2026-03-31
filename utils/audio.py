"""
Audio processing utilities.

Pipeline:
  raw audio (.wav) → resample → mono → trim silence
  → STFT → mel filterbank → log compression → normalize → tensor
"""

import numpy as np
import librosa
import torch
from pathlib import Path
from typing import Tuple, Optional


# ── Constants (match DCASE 2020 Task 2 paper settings) ──────────────────────
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
F_MIN = 20.0
F_MAX = 8000.0
CLIP_DURATION = 2.0   # seconds — crop/pad all clips to this length
TOP_DB = 80.0         # dynamic range for power-to-dB conversion


def load_audio(path: str, sr: int = SAMPLE_RATE,
               duration: Optional[float] = CLIP_DURATION) -> Tuple[np.ndarray, int]:
    """
    Load an audio file, resample, convert to mono, and optionally crop/pad
    to a fixed duration.

    Args:
        path: path to .wav / .mp3 / .flac file
        sr: target sample rate
        duration: if set, crop or zero-pad to this many seconds

    Returns:
        (audio, sr) — float32 numpy array in [-1, 1]
    """
    audio, _ = librosa.load(path, sr=sr, mono=True)

    if duration is not None:
        target_len = int(sr * duration)
        if len(audio) >= target_len:
            audio = audio[:target_len]
        else:
            pad = target_len - len(audio)
            audio = np.pad(audio, (0, pad), mode="constant")

    return audio.astype(np.float32), sr


def compute_mel_spectrogram(audio: np.ndarray, sr: int = SAMPLE_RATE,
                             n_mels: int = N_MELS, n_fft: int = N_FFT,
                             hop_length: int = HOP_LENGTH,
                             f_min: float = F_MIN, f_max: float = F_MAX) -> np.ndarray:
    """
    Compute a log-power mel spectrogram.

    Returns:
        mel_db: (n_mels, T) float32 array in dB scale
    """
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_mels=n_mels, n_fft=n_fft, hop_length=hop_length,
        fmin=f_min, fmax=f_max,
        power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=TOP_DB)
    return mel_db.astype(np.float32)


def normalize_spectrogram(mel_db: np.ndarray) -> np.ndarray:
    """
    Normalize to [0, 1] using global min/max of the spectrogram.
    Consistent with how the autoencoder's Sigmoid output is interpreted.
    """
    min_val = mel_db.min()
    max_val = mel_db.max()
    if max_val - min_val < 1e-6:
        return np.zeros_like(mel_db)
    return (mel_db - min_val) / (max_val - min_val)


def audio_to_tensor(path: str) -> Tuple[torch.Tensor, int, np.ndarray]:
    """
    Full pipeline: file path → model-ready tensor.

    Returns:
        tensor: (1, 1, n_mels, T) ready for the autoencoder
        sr: sample rate
        mel_norm: (n_mels, T) normalized spectrogram (for visualization)
    """
    audio, sr = load_audio(path)
    mel = compute_mel_spectrogram(audio, sr)
    mel_norm = normalize_spectrogram(mel)
    tensor = torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return tensor, sr, mel_norm


class DCASEDataset(torch.utils.data.Dataset):
    """
    Dataset loader for DCASE 2020 Task 2.

    Expected directory structure:
        data/
          fan/
            train/
              normal/
                *.wav
            test/
              normal/
                *.wav
              anomaly/
                *.wav
          pump/
            ...

    Training: load only 'normal' split (unsupervised)
    Testing: load both 'normal' and 'anomaly' with labels
    """

    def __init__(self, root: str, machine_type: str, split: str = "train"):
        self.root = Path(root)
        self.machine_type = machine_type
        self.split = split

        if split == "train":
            normal_dir = self.root / machine_type / "train" / "normal"
            self.files = list(normal_dir.glob("*.wav")) if normal_dir.exists() else []
            self.labels = [0] * len(self.files)
        else:
            normal_dir = self.root / machine_type / "test" / "normal"
            anomaly_dir = self.root / machine_type / "test" / "anomaly"
            normal_files = list(normal_dir.glob("*.wav")) if normal_dir.exists() else []
            anomaly_files = list(anomaly_dir.glob("*.wav")) if anomaly_dir.exists() else []
            self.files = normal_files + anomaly_files
            self.labels = [0] * len(normal_files) + [1] * len(anomaly_files)

        if not self.files:
            raise FileNotFoundError(
                f"No audio files found for machine_type='{machine_type}', split='{split}' "
                f"under {self.root}. Download DCASE 2020 Task 2 from "
                "https://zenodo.org/record/3678171"
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        audio, sr = load_audio(str(self.files[idx]))
        mel = compute_mel_spectrogram(audio, sr)
        mel_norm = normalize_spectrogram(mel)
        tensor = torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0)
        return tensor, self.labels[idx]
