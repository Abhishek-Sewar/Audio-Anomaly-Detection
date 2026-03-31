"""
Evaluation script — run after training to compute AUROC on the test set.

Usage:
    python evaluate.py --machine_type fan --data_dir data/

Outputs a classification report and ROC curve saved to models/roc_curve.png
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from models.autoencoder import SpectrogramAutoencoder
from utils.audio import DCASEDataset
from utils.anomaly import compute_auroc, score_to_severity


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = SpectrogramAutoencoder()
    weights = Path("models/autoencoder_weights.pt")
    if not weights.exists():
        print("No trained weights found. Run train.py first.")
        return
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval().to(device)

    # Load training results for threshold
    results_path = Path("models/training_results.json")
    threshold = 0.025  # fallback
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        threshold = results.get("threshold", threshold)
    print(f"Using threshold: {threshold:.6f}")

    # Test dataset
    try:
        test_ds = DCASEDataset(args.data_dir, args.machine_type, split="test")
    except FileNotFoundError as e:
        print(e)
        return

    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    all_scores, all_labels = [], []
    with torch.no_grad():
        for batch, labels in loader:
            batch = batch.to(device)
            recon = model(batch)
            errors = torch.nn.functional.mse_loss(recon, batch, reduction="none")
            scores = errors.mean(dim=(1, 2, 3)).cpu().numpy()
            all_scores.extend(scores)
            all_labels.extend(labels.numpy())

    scores = np.array(all_scores)
    labels = np.array(all_labels)
    predictions = (scores > threshold).astype(int)

    # Metrics
    tp = ((predictions == 1) & (labels == 1)).sum()
    fp = ((predictions == 1) & (labels == 0)).sum()
    tn = ((predictions == 0) & (labels == 0)).sum()
    fn = ((predictions == 0) & (labels == 1)).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy = (tp + tn) / len(labels)

    try:
        auroc = compute_auroc(scores, labels)
    except Exception:
        auroc = None

    print("\n" + "═" * 45)
    print(f"  Machine type : {args.machine_type}")
    print(f"  Total samples: {len(labels)} ({labels.sum()} anomalous)")
    print("─" * 45)
    print(f"  AUROC        : {auroc:.4f}" if auroc else "  AUROC        : N/A")
    print(f"  Accuracy     : {accuracy:.4f}")
    print(f"  Precision    : {precision:.4f}")
    print(f"  Recall       : {recall:.4f}")
    print(f"  F1 Score     : {f1:.4f}")
    print("─" * 45)
    print(f"  TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print("═" * 45)

    # Save results
    eval_results = {
        "machine_type": args.machine_type,
        "threshold": threshold,
        "auroc": auroc,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}
    }
    out = Path("models/eval_results.json")
    with open(out, "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nResults saved: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--machine_type", default="fan",
                        choices=["fan", "pump", "slider", "valve", "ToyCar", "ToyConveyor"])
    parser.add_argument("--data_dir", default="data/")
    evaluate(parser.parse_args())
