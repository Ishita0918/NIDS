import numpy as np
import pygad
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit

from dl_model import (
    TabularResNetNIDS,
    compute_pos_weight,
    get_cat_metadata,
    get_device,
    set_seed,
)

# ── 1. Reproducibility & Device ───────────────────────────────────────────────
set_seed(42)
DEVICE = get_device()

# ── 2. Load preprocessed data (Train / Val only — Test stays untouched!) ──────
X_train = np.load("X_train.npy")
X_val = np.load("X_val.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_val = np.load("y_val.npy")

NUM_FEATURES = X_train.shape[1]  # 41
print(f"Total features before selection: {NUM_FEATURES} | Device: {DEVICE}")

# Stratified subsample for fast PyTorch GA fitness evaluation (no test leakage)
tr_sub_split = StratifiedShuffleSplit(n_splits=1, train_size=min(8192, len(X_train)), random_state=42)
tr_idx, _ = next(tr_sub_split.split(X_train, y_train))

val_sub_split = StratifiedShuffleSplit(n_splits=1, train_size=min(4096, len(X_val)), random_state=42)
va_idx, _ = next(val_sub_split.split(X_val, y_val))

X_tr_sub_t = torch.as_tensor(X_train[tr_idx], dtype=torch.float32, device=DEVICE)
y_tr_sub_t = torch.as_tensor(y_train[tr_idx], dtype=torch.float32, device=DEVICE)
X_va_sub_t = torch.as_tensor(X_val[va_idx], dtype=torch.float32, device=DEVICE)
y_va_sub_np = y_val[va_idx]
POS_WEIGHT = compute_pos_weight(y_train[tr_idx], DEVICE)


def evaluate_subset_pytorch(
    selected: np.ndarray,
    epochs: int = 4,
    batch_size: int = 1024,
) -> float:
    """Train a lightweight PyTorch neural probe on selected features and score on validation set."""
    cat_pos, cat_cards = get_cat_metadata(selected)
    model = TabularResNetNIDS(
        input_dim=len(selected),
        hidden_dims=[64, 32],
        dropout=0.1,
        cat_positions=cat_pos,
        cat_cardinalities=cat_cards,
        use_residual=False,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    cols_t = torch.as_tensor(selected, dtype=torch.long, device=DEVICE)
    X_tr = X_tr_sub_t.index_select(1, cols_t)
    X_va = X_va_sub_t.index_select(1, cols_t)
    n_samples = X_tr.size(0)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, device=DEVICE)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_tr[idx])
            loss = criterion(logits, y_tr_sub_t[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_va)).cpu().numpy()
    preds = (val_probs > 0.5).astype(int)
    return float(accuracy_score(y_va_sub_np, preds))


# ── 3. Fitness Function (PyTorch DL Probe on Validation Split) ────────────────
def fitness_function(ga_instance, solution, solution_idx):
    selected = np.where(np.round(solution) == 1)[0]
    if len(selected) == 0:
        return 0.0

    accuracy = evaluate_subset_pytorch(selected)
    penalty = 0.001 * len(selected)
    return accuracy - penalty


def on_generation(ga_instance):
    gen = ga_instance.generations_completed
    best_solution, best_fitness, _ = ga_instance.best_solution()
    num_selected = int(np.sum(np.round(best_solution)))
    print(f"Gen {gen:3d} | Best Val Fitness: {best_fitness:.4f} | Features selected: {num_selected}")


def run_feature_selection(num_generations: int = 8, sol_per_pop: int = 10):
    ga_instance = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=4,
        fitness_func=fitness_function,
        sol_per_pop=sol_per_pop,
        num_genes=NUM_FEATURES,
        init_range_low=0,
        init_range_high=1,
        mutation_percent_genes=10,
        parent_selection_type="rank",
        crossover_type="single_point",
        mutation_type="random",
        keep_parents=2,
        random_seed=42,
        on_generation=on_generation,
    )

    print("\n🧬 Starting Genetic Algorithm Feature Selection (PyTorch DL Probe)...")
    print("=" * 65)
    ga_instance.run()

    best_solution, best_fitness, _ = ga_instance.best_solution()
    selected_features = np.where(np.round(best_solution) == 1)[0]

    print("\n" + "=" * 65)
    print("Feature Selection Complete!")
    print(f"   Features selected: {len(selected_features)} out of {NUM_FEATURES}")
    print(f"   Best validation fitness score: {best_fitness:.4f}")
    print(f"   Selected feature indices: {selected_features}")

    X_train_selected = X_train[:, selected_features]
    X_val_selected = X_val[:, selected_features]
    X_test_selected = X_test[:, selected_features]

    np.save("X_train_selected.npy", X_train_selected)
    np.save("X_val_selected.npy", X_val_selected)
    np.save("X_test_selected.npy", X_test_selected)
    np.save("selected_features.npy", selected_features)

    print(f"\n   New X_train shape: {X_train_selected.shape}")
    print(f"   New X_val shape:   {X_val_selected.shape}")
    print(f"   New X_test shape:  {X_test_selected.shape}")
    print("   Files saved: X_train_selected.npy, X_val_selected.npy, X_test_selected.npy, selected_features.npy")


if __name__ == "__main__":
    run_feature_selection()
