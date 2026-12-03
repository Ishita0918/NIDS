import warnings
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

warnings.filterwarnings("ignore")

# ── 1. Reproducibility & Device ───────────────────────────────────────────────
set_seed(42)
DEVICE = get_device()

# ── 2. Load data & best architecture (Train / Val only — zero test leakage) ───
X_train = np.load("X_train_selected.npy")
X_val = np.load("X_val_selected.npy")
y_train = np.load("y_train.npy")
y_val = np.load("y_val.npy")
selected_features = np.load("selected_features.npy")

arch = np.load("best_architecture.npy", allow_pickle=True).item()
NUM_LAYERS = arch["num_layers"]
NEURONS = arch["neurons"]
DROPOUT = arch["dropout"]
INPUT_DIM = X_train.shape[1]
CAT_POS, CAT_CARDS = get_cat_metadata(selected_features)

print(f"Architecture loaded: {NUM_LAYERS} layers | Neurons: {NEURONS} | Dropout: {DROPOUT:.3f} | Device: {DEVICE}")

# Stratified subsample for rapid GA HPO scoring
tr_split = StratifiedShuffleSplit(n_splits=1, train_size=min(16384, len(X_train)), random_state=42)
tr_idx, _ = next(tr_split.split(X_train, y_train))

X_tr_t = torch.as_tensor(X_train[tr_idx], dtype=torch.float32, device=DEVICE)
y_tr_t = torch.as_tensor(y_train[tr_idx], dtype=torch.float32, device=DEVICE)
X_va_t = torch.as_tensor(X_val, dtype=torch.float32, device=DEVICE)
POS_WEIGHT = compute_pos_weight(y_train[tr_idx], DEVICE)

# ── 3. Search Space ───────────────────────────────────────────────────────────
LEARNING_RATES = [0.0005, 0.001, 0.002, 0.005]
BATCH_SIZES = [128, 256, 512, 1024]
EPOCHS_LIST = [15, 25, 35, 50]
OPTIMIZERS = ["adamw", "adam", "rmsprop", "sgd"]


def decode(solution):
    lr = LEARNING_RATES[int(np.clip(round(solution[0]), 0, 3))]
    batch = BATCH_SIZES[int(np.clip(round(solution[1]), 0, 3))]
    epochs = EPOCHS_LIST[int(np.clip(round(solution[2]), 0, 3))]
    optimizer = OPTIMIZERS[int(np.clip(round(solution[3]), 0, 3))]
    return lr, batch, epochs, optimizer


def build_model_and_opt(lr: float, optimizer_name: str):
    model = TabularResNetNIDS(
        input_dim=INPUT_DIM,
        hidden_dims=NEURONS,
        dropout=DROPOUT,
        cat_positions=CAT_POS,
        cat_cardinalities=CAT_CARDS,
        use_residual=True,
    ).to(DEVICE)

    if optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    elif optimizer_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "rmsprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    return model, opt


eval_counter = [0]


def fitness_function(ga_instance, solution, solution_idx):
    eval_counter[0] += 1
    lr, batch, epochs, optimizer_name = decode(solution)
    # Cap proxy epochs for HPO speed while preserving full budget in hyperparams
    proxy_epochs = min(epochs, 6)

    print(f"  [{eval_counter[0]:3d}] LR:{lr} | Batch:{batch} | Epochs:{epochs} | Opt:{optimizer_name}", end=" -> ")

    model, opt = build_model_and_opt(lr, optimizer_name)
    criterion = nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHT)
    n_samples = X_tr_t.size(0)

    model.train()
    for _ in range(proxy_epochs):
        perm = torch.randperm(n_samples, device=DEVICE)
        for start in range(0, n_samples, batch):
            idx = perm[start : start + batch]
            if idx.numel() < 2:
                continue
            opt.zero_grad(set_to_none=True)
            logits = model(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
    acc = float(accuracy_score(y_val, (val_probs > 0.5).astype(int)))
    print(f"Val Acc: {acc:.4f}")
    return acc


def on_generation(ga_instance):
    gen = ga_instance.generations_completed
    best_sol, best_fitness, _ = ga_instance.best_solution()
    lr, batch, epochs, optimizer = decode(best_sol)
    print(f"\nGen {gen} Best -> Val Acc:{best_fitness:.4f} | LR:{lr} | Batch:{batch} | Epochs:{epochs} | Opt:{optimizer}")
    print("-" * 60)


def run_hyperparameter_opt(num_generations: int = 3, sol_per_pop: int = 4):
    print("\n⚙️  Starting Hyperparameter Optimization with GA (PyTorch)...")
    print("=" * 60)

    ga_instance = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=2,
        fitness_func=fitness_function,
        sol_per_pop=sol_per_pop,
        num_genes=4,
        init_range_low=0,
        init_range_high=3,
        mutation_percent_genes=25,
        parent_selection_type="rank",
        crossover_type="single_point",
        mutation_type="random",
        keep_parents=1,
        random_seed=42,
        on_generation=on_generation,
    )
    ga_instance.run()

    best_solution, best_fitness, _ = ga_instance.best_solution()
    best_lr, best_batch, best_epochs, best_optimizer = decode(best_solution)

    print("\n" + "=" * 60)
    print("Hyperparameter Optimization Complete!")
    print(f"   Best Val Accuracy: {best_fitness:.4f}")
    print(f"   Learning Rate:     {best_lr}")
    print(f"   Batch Size:        {best_batch}")
    print(f"   Epochs:            {best_epochs}")
    print(f"   Optimizer:         {best_optimizer}")

    hyperparams = {
        "learning_rate": best_lr,
        "batch_size": best_batch,
        "epochs": best_epochs,
        "optimizer": best_optimizer,
    }
    np.save("best_hyperparams.npy", hyperparams)
    print("\n   Saved: best_hyperparams.npy")


if __name__ == "__main__":
    run_hyperparameter_opt()
