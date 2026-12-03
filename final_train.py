import json
import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import torch

from dl_model import (
    TabularResNetNIDS,
    compute_pos_weight,
    create_dataloaders,
    evaluate_predictions,
    find_best_threshold,
    get_cat_metadata,
    get_device,
    predict_proba_tensor,
    set_seed,
    train_nids_model,
)

warnings.filterwarnings("ignore")


def plot_training_history(history: dict, out_path: str = "training_history.png") -> None:
    """Save accuracy and loss curves for training and validation splits."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0D1B2A")

    for ax in (ax1, ax2):
        ax.set_facecolor("#1A2E40")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#00B4D8")

    ax1.plot(history["accuracy"], label="Train", color="#00B4D8", linewidth=2)
    ax1.plot(history["val_accuracy"], label="Val", color="#FFB703", linewidth=2)
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(facecolor="#0D1B2A", labelcolor="white")
    ax1.grid(True, alpha=0.2)

    ax2.plot(history["loss"], label="Train", color="#00B4D8", linewidth=2)
    ax2.plot(history["val_loss"], label="Val", color="#FFB703", linewidth=2)
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(facecolor="#0D1B2A", labelcolor="white")
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    # 1. Reproducibility & Device
    set_seed(42)
    device = get_device()

    # 2. Load clean Train / Val / Test splits
    X_train = np.load("X_train_selected.npy")
    X_val = np.load("X_val_selected.npy")
    X_test = np.load("X_test_selected.npy")
    y_train = np.load("y_train.npy")
    y_val = np.load("y_val.npy")
    y_test = np.load("y_test.npy")
    selected_features = np.load("selected_features.npy")

    arch = np.load("best_architecture.npy", allow_pickle=True).item()
    neurons = arch["neurons"]
    dropout = float(arch["dropout"])

    lr = 1e-3
    batch_size = 256
    max_epochs = 50
    if os.path.exists("best_hyperparams.npy"):
        hp = np.load("best_hyperparams.npy", allow_pickle=True).item()
        lr = float(hp.get("learning_rate", lr))
        batch_size = int(hp.get("batch_size", batch_size))
        max_epochs = max(int(hp.get("epochs", max_epochs)), 30)

    input_dim = X_train.shape[1]
    cat_pos, cat_cards = get_cat_metadata(selected_features)

    print("=" * 60)
    print("    FINAL PYTORCH DEEP LEARNING NIDS (TabularResNetNIDS)")
    print("=" * 60)
    print(f"  Device         : {device}")
    print(f"  Input Features : {input_dim} (Categorical idx positions: {cat_pos})")
    print(f"  Hidden Dims    : {neurons}")
    print(f"  Dropout        : {dropout:.3f}")
    print(f"  Batch Size     : {batch_size}")
    print(f"  Max Epochs     : {max_epochs}")
    print(f"  Optimizer      : AdamW (lr={lr}, weight_decay=1e-4)")
    print(f"  Splits         : Train={len(X_train):,} | Val={len(X_val):,} | Test={len(X_test):,}")
    print("=" * 60)

    # 3. DataLoaders & Class Imbalance Weight (computed strictly on train)
    train_loader, val_loader, _ = create_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    pos_weight = compute_pos_weight(y_train, device)
    print(f"  Positive Class Weight (Attack/Normal ratio): {pos_weight.item():.4f}")

    # 4. Build Model
    model = TabularResNetNIDS(
        input_dim=input_dim,
        hidden_dims=neurons,
        dropout=dropout,
        cat_positions=cat_pos,
        cat_cardinalities=cat_cards,
        use_residual=True,
    )
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable Parameters: {total_params:,}")

    # 5. Train with Validation Tracking, LR Scheduler, Early Stopping & Checkpoint
    print("\nTraining started...")
    print("=" * 60)
    ckpt_path = "hybrid_metaheuristic_model.pt"
    history = train_nids_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=max_epochs,
        lr=lr,
        weight_decay=1e-4,
        pos_weight=pos_weight,
        patience=10,
        checkpoint_path=ckpt_path,
        checkpoint_meta={"selected_features": selected_features.tolist()},
        verbose=True,
    )

    # 6. Tune Decision Threshold strictly on Validation Split (zero test leakage)
    print("\nFinding best decision threshold on validation split...")
    val_probs = predict_proba_tensor(model, X_val, device)
    best_thresh, best_val_f1 = find_best_threshold(y_val, val_probs)
    print(f"  Validation Best Threshold : {best_thresh:.2f}")
    print(f"  Validation Best F1 Score  : {best_val_f1:.4f}")

    # 7. Final Evaluation on Held-Out Test Set (NSL-KDD Test+)
    test_probs = predict_proba_tensor(model, X_test, device)
    res_default = evaluate_predictions(y_test, test_probs, threshold=0.5)
    res_tuned = evaluate_predictions(y_test, test_probs, threshold=best_thresh)

    metrics_payload = {
        "model_name": "TabularResNetNIDS",
        "framework": "PyTorch",
        "device_trained": str(device),
        "input_dim": int(input_dim),
        "selected_features": [int(x) for x in selected_features.tolist()],
        "cat_positions": [int(x) for x in cat_pos],
        "cat_cardinalities": [int(x) for x in cat_cards],
        "hidden_dims": [int(x) for x in neurons],
        "dropout": float(dropout),
        "total_params": int(total_params),
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "scheduler": "ReduceLROnPlateau",
        "loss_fn": "BCEWithLogitsLoss",
        "learning_rate": float(lr),
        "batch_size": int(batch_size),
        "max_epochs": int(max_epochs),
        "epochs_trained": len(history["loss"]),
        "splits": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "best_threshold": float(best_thresh),
        "best_val_f1": float(best_val_f1),
        "best_val_loss": float(min(history["val_loss"])),
        "best_val_acc": float(max(history["val_accuracy"])),
        "history": {
            k: [float(v) for v in vals] for k, vals in history.items()
        },
        "test_metrics": {
            "threshold": float(best_thresh),
            "accuracy": float(res_tuned["accuracy"]),
            "precision": float(res_tuned["precision"]),
            "recall": float(res_tuned["recall"]),
            "f1": float(res_tuned["f1"]),
            "roc_auc": float(res_tuned["roc_auc"]),
            "confusion_matrix": res_tuned["confusion_matrix"].tolist(),
        },
        "default_threshold_metrics": {
            "threshold": 0.5,
            "accuracy": float(res_default["accuracy"]),
            "precision": float(res_default["precision"]),
            "recall": float(res_default["recall"]),
            "f1": float(res_default["f1"]),
            "roc_auc": float(res_default["roc_auc"]),
        },
    }

    # Persist optimal threshold, history, and test metrics inside checkpoint + JSON
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["best_threshold"] = best_thresh
    ckpt["training_metrics"] = metrics_payload
    torch.save(ckpt, ckpt_path)

    with open("training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\n" + "=" * 60)
    print("        FINAL HELD-OUT TEST EVALUATION (KDDTest+)")
    print("=" * 60)
    print(
        f"  [Threshold = 0.50] Acc: {res_default['accuracy']*100:.2f}% | "
        f"Prec: {res_default['precision']:.4f} | Rec: {res_default['recall']:.4f} | "
        f"F1: {res_default['f1']:.4f} | ROC-AUC: {res_default['roc_auc']:.4f}"
    )
    print(
        f"  [Threshold = {best_thresh:.2f}] Acc: {res_tuned['accuracy']*100:.2f}% | "
        f"Prec: {res_tuned['precision']:.4f} | Rec: {res_tuned['recall']:.4f} | "
        f"F1: {res_tuned['f1']:.4f} | ROC-AUC: {res_tuned['roc_auc']:.4f}"
    )
    print("=" * 60)

    cm = res_tuned["confusion_matrix"]
    print("\n  Confusion Matrix (at tuned threshold):")
    print(f"  ┌─────────────┬──────────┬──────────┐")
    print(f"  │             │ Pred NOR │ Pred ATK │")
    print(f"  ├─────────────┼──────────┼──────────┤")
    print(f"  │ Actual NOR  │  {cm[0][0]:6d}  │  {cm[0][1]:6d}  │")
    print(f"  │ Actual ATK  │  {cm[1][0]:6d}  │  {cm[1][1]:6d}  │")
    print(f"  └─────────────┴──────────┴──────────┘")

    print("\n" + res_tuned["classification_report"])

    # 8. Plot Training History
    plot_training_history(history, "training_history.png")
    print("  Graph saved : training_history.png")
    print(f"  Model saved : {ckpt_path}")
    print("\nALL DONE!")


if __name__ == "__main__":
    main()
