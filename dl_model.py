import os
import pickle
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Automatically select CUDA, Apple MPS, or CPU device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class NIDSDataset(Dataset):
    """PyTorch Dataset for tabular network intrusion detection."""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def create_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    batch_size: int = 256,
    num_workers: int = 0,
):
    """Create train, validation, and optional test PyTorch DataLoaders."""
    train_ds = NIDSDataset(X_train, y_train)
    val_ds = NIDSDataset(X_val, y_val)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = None
    if X_test is not None and y_test is not None:
        test_ds = NIDSDataset(X_test, y_test)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
        )

    return train_loader, val_loader, test_loader


class ResidualTabularBlock(nn.Module):
    """Residual block for tabular features: Linear -> BN -> SiLU -> Dropout -> Linear -> BN + Skip."""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x) + x
        return self.dropout(self.act(out))


class TabularResNetNIDS(nn.Module):
    """
    Deep Tabular Neural Network for Network Intrusion Detection.

    Supports learned embeddings for any categorical feature indices present in the
    input tensor alongside continuous numerical features, followed by BatchNorm/SiLU/
    Dropout projection layers and Residual Tabular Blocks.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        cat_positions: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        use_residual: bool = True,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128, 64]

        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.dropout = float(dropout)
        self.cat_positions = list(cat_positions) if cat_positions else []
        self.cat_cardinalities = list(cat_cardinalities) if cat_cardinalities else []
        self.use_residual = use_residual

        cat_pos_set = set(self.cat_positions)
        self.num_positions = [i for i in range(input_dim) if i not in cat_pos_set]

        self.embeddings = nn.ModuleList()
        emb_total_dim = 0
        for card in self.cat_cardinalities:
            emb_dim = min(16, max(4, (card + 1) // 2))
            self.embeddings.append(nn.Embedding(num_embeddings=card, embedding_dim=emb_dim))
            emb_total_dim += emb_dim

        num_dim = len(self.num_positions)
        self.num_norm = nn.BatchNorm1d(num_dim) if num_dim > 0 else None
        in_features = num_dim + emb_total_dim

        backbone = []
        prev_dim = in_features
        for i, h_dim in enumerate(self.hidden_dims):
            backbone.append(nn.Linear(prev_dim, h_dim))
            backbone.append(nn.BatchNorm1d(h_dim))
            backbone.append(nn.SiLU())
            backbone.append(nn.Dropout(self.dropout))
            if self.use_residual and i < len(self.hidden_dims) - 1:
                backbone.append(ResidualTabularBlock(h_dim, dropout=self.dropout))
            prev_dim = h_dim

        self.backbone = nn.Sequential(*backbone)
        self.head = nn.Linear(prev_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.num_positions:
            x_num = x[:, self.num_positions]
            if self.num_norm is not None:
                x_num = self.num_norm(x_num)
            parts.append(x_num)

        if self.cat_positions:
            for pos, emb, card in zip(self.cat_positions, self.embeddings, self.cat_cardinalities):
                idx = x[:, pos].long().clamp(min=0, max=card - 1)
                parts.append(emb(idx))

        h = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        h = self.backbone(h)
        return self.head(h).squeeze(-1)


def compute_pos_weight(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute positive-class weight from training labels only."""
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    ratio = n_neg / max(n_pos, 1.0)
    return torch.tensor([ratio], dtype=torch.float32, device=device)


@torch.no_grad()
def predict_proba_tensor(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Run batched inference and return sigmoid probabilities as a 1D float32 NumPy array."""
    model.eval()
    ds = NIDSDataset(X)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs = []
    for batch_x in loader:
        batch_x = batch_x.to(device)
        logits = model(batch_x)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute classification metrics matching and extending the original pipeline."""
    y_pred = (probs > threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Normal", "Attack"], zero_division=0
        ),
        "y_pred": y_pred,
    }


def find_best_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    low: float = 0.10,
    high: float = 0.90,
    step: float = 0.02,
) -> tuple[float, float]:
    """Find optimal F1 decision threshold strictly on validation data (no test leakage)."""
    best_thresh = 0.5
    best_f1 = -1.0
    for t in np.arange(low, high + 1e-9, step):
        preds_t = (val_probs > t).astype(int)
        score = f1_score(y_val, preds_t, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(round(float(t), 4))
    return best_thresh, float(best_f1)


def train_nids_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    pos_weight: torch.Tensor | None = None,
    patience: int = 12,
    checkpoint_path: str = "hybrid_metaheuristic_model.pt",
    checkpoint_meta: dict | None = None,
    verbose: bool = True,
) -> dict:
    """
    Train TabularResNetNIDS with AdamW, ReduceLROnPlateau, gradient clipping,
    validation tracking, early stopping, and best-checkpoint saving.
    """
    model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )

    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": [], "val_f1": []}
    best_val_loss = float("inf")
    best_val_f1 = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss += loss.item() * bx.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            train_correct += int((preds == by).sum().item())
            train_total += bx.size(0)

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_probs_list = []
        val_targets_list = []
        val_total = 0

        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss += loss.item() * bx.size(0)
                val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
                val_targets_list.append(by.cpu().numpy())
                val_total += bx.size(0)

        val_loss /= max(val_total, 1)
        val_probs = np.concatenate(val_probs_list, axis=0)
        val_targets = np.concatenate(val_targets_list, axis=0)
        val_preds = (val_probs > 0.5).astype(int)
        val_acc = float(accuracy_score(val_targets, val_preds))
        val_f1 = float(f1_score(val_targets, val_preds, zero_division=0))

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        history["val_f1"].append(val_f1)

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"loss: {train_loss:.4f} acc: {train_acc:.4f} | "
                f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f} val_f1: {val_f1:.4f} | "
                f"lr: {current_lr:.6f}"
            )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            if checkpoint_path:
                payload = {
                    "model_state_dict": best_state,
                    "model_config": {
                        "input_dim": model.input_dim,
                        "hidden_dims": model.hidden_dims,
                        "dropout": model.dropout,
                        "cat_positions": model.cat_positions,
                        "cat_cardinalities": model.cat_cardinalities,
                        "use_residual": model.use_residual,
                    },
                    "best_val_loss": best_val_loss,
                    "best_val_f1": best_val_f1,
                }
                if checkpoint_meta:
                    payload.update(checkpoint_meta)
                torch.save(payload, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch} (best val_loss: {best_val_loss:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


def load_nids_checkpoint(
    checkpoint_path: str = "hybrid_metaheuristic_model.pt",
    device: torch.device | None = None,
) -> tuple[TabularResNetNIDS, dict]:
    """Load saved TabularResNetNIDS checkpoint and metadata."""
    if device is None:
        device = get_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    model = TabularResNetNIDS(**cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


_CAT_CARDS_CACHE: dict[int, int] | None = None


COL_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]
FEATURE_COLS = COL_NAMES[:41]
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
CATEGORICAL_INDICES = [FEATURE_COLS.index(c) for c in CATEGORICAL_COLS]
NUMERICAL_COLS = [c for c in FEATURE_COLS if c not in CATEGORICAL_COLS]
LOG1P_COLS = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "count", "srv_count",
    "dst_host_count", "dst_host_srv_count",
]


class NIDSPreprocessor:
    """
    Leak-free tabular preprocessor for NSL-KDD.

    - Fits categorical vocabularies (index 0 reserved for <UNK>) strictly on train_df.
    - Applies log1p to heavy-tailed non-negative numerical features and StandardScaler
      fit strictly on train_df.
    - Preserves all 41 column positions so GA feature indices remain 1:1 aligned.
    """

    def __init__(self):
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.cat_cardinalities: dict[int, int] = {}
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "NIDSPreprocessor":
        self.cat_maps = {}
        self.cat_cardinalities = {}
        for col, idx in zip(CATEGORICAL_COLS, CATEGORICAL_INDICES):
            unique_vals = sorted(df[col].astype(str).unique().tolist())
            mapping = {val: i + 1 for i, val in enumerate(unique_vals)}
            self.cat_maps[col] = mapping
            self.cat_cardinalities[idx] = len(unique_vals) + 1

        num_df = self._prepare_numerical(df)
        self.scaler.fit(num_df.values)
        self.fitted = True
        return self

    def _prepare_numerical(self, df: pd.DataFrame) -> pd.DataFrame:
        num_df = df[NUMERICAL_COLS].astype(np.float64).copy()
        for col in LOG1P_COLS:
            num_df[col] = np.log1p(np.clip(num_df[col].values, a_min=0.0, a_max=None))
        return num_df

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("NIDSPreprocessor must be fitted before transform().")

        df_work = df.copy()
        for col in FEATURE_COLS:
            if col not in df_work.columns:
                df_work[col] = 0

        num_df = self._prepare_numerical(df_work)
        num_scaled = self.scaler.transform(num_df.values).astype(np.float32)

        out = np.zeros((len(df_work), len(FEATURE_COLS)), dtype=np.float32)
        num_idx_map = {col: j for j, col in enumerate(NUMERICAL_COLS)}

        for i, col in enumerate(FEATURE_COLS):
            if col in self.cat_maps:
                mapping = self.cat_maps[col]
                out[:, i] = (
                    df_work[col].astype(str).map(lambda v: mapping.get(v, 0)).astype(np.float32).values
                )
            else:
                out[:, i] = num_scaled[:, num_idx_map[col]]

        return out


def get_cat_metadata(
    selected_features: np.ndarray | list[int],
    preprocessor_path: str = "preprocessor.pkl",
) -> tuple[list[int], list[int]]:
    """Map selected feature indices to categorical positions and cardinalities."""
    global _CAT_CARDS_CACHE
    if _CAT_CARDS_CACHE is None:
        if not os.path.exists(preprocessor_path):
            return [], []
        with open(preprocessor_path, "rb") as f:
            preprocessor = pickle.load(f)
        _CAT_CARDS_CACHE = getattr(preprocessor, "cat_cardinalities", {})

    cat_positions = []
    cat_cardinalities = []
    for pos, orig_idx in enumerate(selected_features):
        orig_idx = int(orig_idx)
        if orig_idx in _CAT_CARDS_CACHE:
            cat_positions.append(pos)
            cat_cardinalities.append(int(_CAT_CARDS_CACHE[orig_idx]))
    return cat_positions, cat_cardinalities
