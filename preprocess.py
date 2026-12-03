import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from dl_model import COL_NAMES, FEATURE_COLS, NIDSPreprocessor


def to_binary(label: str) -> int:
    return 0 if str(label).strip().rstrip(".").lower() == "normal" else 1


def run_preprocessing(
    train_file: str = "KDDTrain+.txt",
    test_file: str = "KDDTest+.txt",
    val_size: float = 0.15,
    random_state: int = 42,
):
    if not (os.path.exists(train_file) and os.path.exists(test_file)):
        raise FileNotFoundError(f"Dataset files not found: {train_file}, {test_file}")

    raw_train_df = pd.read_csv(train_file, header=None, names=COL_NAMES)
    raw_test_df = pd.read_csv(test_file, header=None, names=COL_NAMES)

    raw_train_df.drop("difficulty", axis=1, errors="ignore", inplace=True)
    raw_test_df.drop("difficulty", axis=1, errors="ignore", inplace=True)

    y_full_train = raw_train_df["label"].apply(to_binary).values.astype(np.int64)
    y_test = raw_test_df["label"].apply(to_binary).values.astype(np.int64)

    X_full_train_df = raw_train_df[FEATURE_COLS].reset_index(drop=True)
    X_test_df = raw_test_df[FEATURE_COLS].reset_index(drop=True)

    # Clean stratified Train / Validation split BEFORE any fitting (zero data leakage)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(X_full_train_df, y_full_train))

    train_df = X_full_train_df.iloc[train_idx].reset_index(drop=True)
    val_df = X_full_train_df.iloc[val_idx].reset_index(drop=True)
    y_train = y_full_train[train_idx]
    y_val = y_full_train[val_idx]

    preprocessor = NIDSPreprocessor().fit(train_df)

    X_train = preprocessor.transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(X_test_df)

    np.save("X_train.npy", X_train)
    np.save("X_val.npy", X_val)
    np.save("X_test.npy", X_test)
    np.save("y_train.npy", y_train)
    np.save("y_val.npy", y_val)
    np.save("y_test.npy", y_test)

    with open("preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)

    print("=" * 60)
    print("  NSL-KDD PREPROCESSING COMPLETE (ZERO DATA LEAKAGE)")
    print("=" * 60)
    print(f"  Train shape : {X_train.shape} | Attack ratio: {y_train.mean():.4f}")
    print(f"  Val shape   : {X_val.shape}   | Attack ratio: {y_val.mean():.4f}")
    print(f"  Test shape  : {X_test.shape}  | Attack ratio: {y_test.mean():.4f}")
    print(f"  Cat cardinalities: {preprocessor.cat_cardinalities}")
    print("  Saved: X_train.npy, X_val.npy, X_test.npy, y_train.npy, y_val.npy, y_test.npy, preprocessor.pkl")


if __name__ == "__main__":
    run_preprocessing()
