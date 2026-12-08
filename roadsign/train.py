"""Train and evaluate a two-head CNN on GTSRB plus synthetic occlusion."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import load_arrays, track_split, cap_per_class
from .model import RoadSignCNN
from .occluders import apply_occlusion
from .signnames import NUM_CLASSES


class PairedSigns(Dataset):
    """Each source image appears once clean and once with a synthetic occluder.

    The fixed seed and split-specific random pool prevent sprite reuse across splits.
    """
    def __init__(self, images: np.ndarray, classes: np.ndarray, seed: int):
        self.images = images
        self.classes = classes.astype(np.int64)
        self.seed = int(seed)

    def __len__(self):
        return 2 * len(self.images)

    def __getitem__(self, item):
        idx, occluded = divmod(int(item), 2)
        image = self.images[idx]
        if occluded:
            # One deterministic seed per image; different across train/val/test.
            image = apply_occlusion(image, np.random.default_rng(self.seed + idx)).image
        pixels = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        return pixels, torch.tensor(int(self.classes[idx])), torch.tensor(occluded)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(x, y, seed, batch_size, shuffle, workers=0):
    return DataLoader(PairedSigns(x, y, seed), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available())


def run_epoch(model, loader, device, optimizer=None, sign_weight=1.0, occ_weight=1.0):
    training = optimizer is not None
    model.train(training)
    running_loss = 0.0
    correct_sign = correct_occ = total = 0
    with torch.set_grad_enabled(training):
        for image, sign, occluded in loader:
            image, sign, occluded = image.to(device), sign.to(device), occluded.to(device)
            logits_sign, logits_occ = model(image)
            loss = sign_weight * nn.functional.cross_entropy(logits_sign, sign) + (
                occ_weight * nn.functional.cross_entropy(logits_occ, occluded))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            n = len(sign)
            running_loss += float(loss.item()) * n
            correct_sign += int((logits_sign.argmax(1) == sign).sum())
            correct_occ += int((logits_occ.argmax(1) == occluded).sum())
            total += n
    return {"loss": running_loss / total, "sign_accuracy": correct_sign / total,
            "occlusion_accuracy": correct_occ / total}


@torch.no_grad()
def evaluate(model, loader, device):
    """True held-out paired test evaluation: sign accuracy, occlusion precision/recall/F1."""
    model.eval()
    true_sign, pred_sign, true_occ, pred_occ, prob_occ = [], [], [], [], []
    for image, sign, occ in loader:
        sign_logits, occ_logits = model(image.to(device))
        true_sign.extend(sign.numpy().tolist())
        pred_sign.extend(sign_logits.argmax(1).cpu().numpy().tolist())
        true_occ.extend(occ.numpy().tolist())
        pred_occ.extend(occ_logits.argmax(1).cpu().numpy().tolist())
        prob_occ.extend(occ_logits.softmax(1)[:, 1].cpu().numpy().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_occ, pred_occ, labels=[1], average="binary", zero_division=0)
    y_true, y_pred = np.asarray(true_sign), np.asarray(pred_sign)
    has_occlusion = np.asarray(true_occ).astype(bool)
    return {
        "sign_accuracy": float(accuracy_score(y_true, y_pred)),
        "clean_sign_accuracy": float(accuracy_score(y_true[~has_occlusion], y_pred[~has_occlusion])),
        "occluded_sign_accuracy": float(accuracy_score(y_true[has_occlusion], y_pred[has_occlusion])),
        "occlusion_accuracy": float(accuracy_score(true_occ, pred_occ)),
        "occlusion_precision": float(precision),
        "occlusion_recall": float(recall),
        "occlusion_f1": float(f1),
        "occlusion_confusion_matrix": confusion_matrix(true_occ, pred_occ, labels=[0, 1]).tolist(),
        "sample_count": len(true_occ),
    }


def plot_training(history: list[dict], output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, ax in [("loss", axes[0]), ("occlusion_accuracy", axes[1])]:
        ax.plot([h["train"][key] for h in history], label="train")
        ax.plot([h["val"][key] for h in history], label="validation")
        ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="GTSRB dual-head road-sign occlusion classifier")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Extracted GTSRB directory containing Train.csv and Test.csv")
    parser.add_argument("--cache", type=Path, default=Path("data/gtsrb_32.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--cap-per-class", type=int, default=0,
                        help="Optional per-class train/validation cap for faster CPU runs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_arrays(args.data_root, args.cache)
    training_indices, validation_indices = track_split(data.y_train, data.groups, seed=args.seed)
    training_indices = cap_per_class(data.y_train, training_indices, args.cap_per_class, args.seed)
    validation_indices = cap_per_class(data.y_train, validation_indices, args.cap_per_class, args.seed + 1)
    train_loader = make_loader(data.x_train[training_indices], data.y_train[training_indices],
                               args.seed + 100_000, args.batch_size, True)
    validation_loader = make_loader(data.x_train[validation_indices], data.y_train[validation_indices],
                                    args.seed + 200_000, args.batch_size, False)
    test_loader = make_loader(data.x_test, data.y_test, args.seed + 300_000, args.batch_size, False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RoadSignCNN(NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_loss, stale, history = float("inf"), 0, []
    for epoch in range(args.epochs):
        train_stats = run_epoch(model, train_loader, device, optimizer)
        val_stats = run_epoch(model, validation_loader, device)
        history.append({"epoch": epoch + 1, "train": train_stats, "val": val_stats})
        print(f"epoch {epoch+1}/{args.epochs}: train loss={train_stats['loss']:.3f}, "
              f"val loss={val_stats['loss']:.3f}, val occ acc={val_stats['occlusion_accuracy']:.3f}", flush=True)
        if val_stats["loss"] < best_loss:
            best_loss = val_stats["loss"]
            stale = 0
            torch.save(model.state_dict(), args.output / "best_model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping triggered")
                break
    model.load_state_dict(torch.load(args.output / "best_model.pt", map_location=device, weights_only=True))
    report = evaluate(model, test_loader, device)
    report["dataset"] = "GTSRB"
    report["model"] = "RoadSignCNN"
    report["split"] = {"train": len(training_indices), "validation": len(validation_indices),
                       "test": len(data.y_test)}
    (args.output / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    plot_training(history, args.output / "training_curves.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
