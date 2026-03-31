"""
Training script for the audio anomaly detection autoencoder.

Usage:
    python train.py --machine_type fan --data_dir data/ --epochs 50

The model trains ONLY on normal samples (unsupervised anomaly detection).
After training, it evaluates AUROC on the test set and saves:
  - models/autoencoder_weights.pt
  - models/training_results.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from models.autoencoder import SpectrogramAutoencoder, AnomalyDetector
from utils.audio import DCASEDataset
from utils.anomaly import compute_auroc


def train_epoch(model: nn.Module, loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    for batch, _ in loader:
        batch = batch.to(device)
        recon = model(batch)
        loss = nn.functional.mse_loss(recon, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    all_scores, all_labels = [], []
    total_loss = 0.0
    for batch, labels in loader:
        batch = batch.to(device)
        recon = model(batch)
        loss_per_sample = nn.functional.mse_loss(recon, batch, reduction="none")
        scores = loss_per_sample.mean(dim=(1, 2, 3)).cpu().numpy()
        all_scores.extend(scores)
        all_labels.extend(labels.numpy())
        total_loss += nn.functional.mse_loss(recon, batch).item()
    return (total_loss / len(loader),
            np.array(all_scores), np.array(all_labels))


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    print(f"Machine type: {args.machine_type}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_dataset = DCASEDataset(args.data_dir, args.machine_type, split="train")
    val_size = max(1, int(0.1 * len(train_dataset)))
    train_size = len(train_dataset) - val_size
    train_ds, val_ds = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=2)

    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    # Try to load test set for AUROC evaluation
    try:
        test_dataset = DCASEDataset(args.data_dir, args.machine_type, split="test")
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=2)
        has_test = True
        print(f"Test samples: {len(test_dataset)}")
    except FileNotFoundError:
        has_test = False
        print("No test set found — skipping AUROC evaluation")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SpectrogramAutoencoder(n_mels=128, latent_dim=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    history = []
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    print("\n" + "─" * 55)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Time':>8}")
    print("─" * 55)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss, _, _ = evaluate(model, val_loader, device)
        scheduler.step()

        elapsed = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        marker = " ←" if val_loss < best_val_loss else ""
        print(f"{epoch:>6} {train_loss:>12.6f} {val_loss:>12.6f} {elapsed:>7.1f}s{marker}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / "autoencoder_weights.pt")

    print("─" * 55)
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"Weights saved: models/autoencoder_weights.pt")

    # ── Fit threshold & evaluate AUROC ────────────────────────────────────────
    model.load_state_dict(torch.load(output_dir / "autoencoder_weights.pt",
                                     map_location=device))
    detector = AnomalyDetector(model, k=args.threshold_k)

    val_loss, val_scores, _ = evaluate(model, val_loader, device)
    threshold = detector.fit_threshold(val_scores.tolist())
    print(f"\nFitted threshold (mean + {args.threshold_k}σ): {threshold:.6f}")

    auroc = None
    if has_test:
        _, test_scores, test_labels = evaluate(model, test_loader, device)
        try:
            auroc = compute_auroc(test_scores, test_labels)
            print(f"Test AUROC: {auroc:.4f}")
        except Exception as e:
            print(f"AUROC skipped: {e}")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "machine_type": args.machine_type,
        "epochs": args.epochs,
        "best_val_loss": best_val_loss,
        "threshold": threshold,
        "auroc": auroc,
        "history": history,
    }
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved: models/training_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train audio anomaly detection autoencoder")
    parser.add_argument("--machine_type", type=str, default="fan",
                        choices=["fan", "pump", "slider", "valve", "ToyCar", "ToyConveyor"],
                        help="DCASE machine type to train on")
    parser.add_argument("--data_dir", type=str, default="data/",
                        help="Root dir containing DCASE 2020 Task 2 data")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threshold_k", type=float, default=3.0,
                        help="Threshold = mean + k * std of val reconstruction errors")
    args = parser.parse_args()
    train(args)
