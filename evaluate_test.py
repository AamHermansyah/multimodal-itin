"""
evaluate_test.py — Evaluate itin_best.pt on the KIDO test set (1,632 samples).

Overwrites all files in Dataset/Results/ EXCEPT training_curves.{png,md},
which reflect training history and should not change.
"""

from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader
from transformers import BertModel

from itin_model import ITINConfig, ITINEmotionClassifier
from train_itin import (
    EmotionMultimodalDataset,
    collate_fn,
    evaluate_full,
    save_classification_report,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_pr_curve,
    plot_per_class_metrics,
    compute_ece,
    plot_calibration_curve,
    plot_calibration_bars,
    plot_va_scatter,
    save_error_gallery,
)


class _SubsetCompat:
    """Thin wrapper so save_error_gallery works with a plain EmotionMultimodalDataset.

    save_error_gallery accesses val_ds.dataset.samples[idx][0], assuming a
    torch.utils.data.Subset.  This shim provides the same interface.
    """

    def __init__(self, ds):
        self.dataset = ds
        self.indices = list(range(len(ds)))


def main():
    dataset_root = Path("./Dataset")
    ckpt_path = dataset_root / "Checkpoints" / "itin_best.pt"
    results_dir = dataset_root / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load checkpoint ──────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ITINConfig(**ckpt["cfg"])
    class_names = ckpt["classes"]
    print(f"Classes: {class_names}")
    print(f"Config: img_dim={cfg.img_dim}, use_va={cfg.use_va}, dropout={cfg.dropout}")

    # ── Rebuild model ─────────────────────────────────────────────────────────
    print("\nLoading BERT...")
    bert = BertModel.from_pretrained("bert-base-uncased")
    print("Loading ResNet18...")
    resnet18 = torchvision.models.resnet18(weights="DEFAULT")

    model = ITINEmotionClassifier(cfg, bert=bert, resnet18=resnet18).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print("Model loaded.")

    # ── Test dataset ──────────────────────────────────────────────────────────
    print("\nBuilding test dataset...")
    test_ds = EmotionMultimodalDataset(
        dataset_root=dataset_root,
        split="test",
        max_len=cfg.max_len,
        k_regions=36,
        img_dim=cfg.img_dim,
        use_va=cfg.use_va,
        va_dir=dataset_root / "VA",
    )
    print(f"Test samples: {len(test_ds)}")

    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\nRunning evaluation on test set...")
    final_acc, all_preds, all_labels, all_probs, all_va = evaluate_full(
        model, test_loader, device, use_va=cfg.use_va
    )
    print(f"Test Accuracy: {final_acc:.4f}")

    # ── Generate outputs ──────────────────────────────────────────────────────
    print("\n1. Classification report...")
    report, f1_macro, f1_weighted = save_classification_report(
        all_labels, all_preds, class_names, results_dir / "classification_report.txt"
    )

    print("2. Confusion matrix...")
    plot_confusion_matrix(all_labels, all_preds, class_names, results_dir / "confusion_matrix.png")

    print("3. ROC and PR curves...")
    plot_roc_curve(all_labels, all_probs, class_names, results_dir / "roc_curve.png")
    plot_pr_curve(all_labels, all_probs, class_names, results_dir / "pr_curve.png")

    print("4. Per-class metrics...")
    plot_per_class_metrics(all_labels, all_preds, class_names, results_dir / "per_class_metrics.png")

    print("5. Calibration...")
    ece = compute_ece(all_probs, all_labels, n_bins=10)
    plot_calibration_curve(all_probs, all_labels, results_dir / "calibration_curve.png", n_bins=10)
    plot_calibration_bars(all_probs, all_labels, results_dir / "calibration_bars.png", n_bins=10)

    if cfg.use_va:
        print("6. VA scatter plot...")
        plot_va_scatter(all_va, all_labels, class_names, results_dir / "va_scatter.png")

    print("7. Error gallery...")
    save_error_gallery(
        _SubsetCompat(test_ds),
        all_preds,
        all_labels,
        class_names,
        results_dir / "error_gallery",
        max_samples=16,
        cols=4,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TEST SET RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Accuracy:      {final_acc:.4f}")
    print(f"  F1 (Macro):    {f1_macro:.4f}")
    print(f"  F1 (Weighted): {f1_weighted:.4f}")
    print(f"  ECE:           {ece:.4f}")
    print(f"\n  Classes: {class_names}")
    print("\n" + "-" * 60)
    print("Classification Report:")
    print("-" * 60)
    print(report)
    print("=" * 60)
    print(f"\nAll outputs saved to: {results_dir}")
    print("  NOTE: training_curves.{{png,md}} were NOT overwritten.")


if __name__ == "__main__":
    main()
