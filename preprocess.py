import numpy as np
import pandas as pd
import struct
import os

ARCHIVE_DIR = os.path.join(os.path.dirname(__file__), "archive")

TRAIN_IMAGES = os.path.join(ARCHIVE_DIR, "train-images.idx3-ubyte")
TRAIN_LABELS = os.path.join(ARCHIVE_DIR, "train-labels.idx1-ubyte")
TEST_IMAGES  = os.path.join(ARCHIVE_DIR, "t10k-images.idx3-ubyte")
TEST_LABELS  = os.path.join(ARCHIVE_DIR, "t10k-labels.idx1-ubyte")


def read_idx_images(path: str) -> np.ndarray:
    """Read an IDX3-ubyte image file and return shape (N, 784) float64 array."""
    with open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in {path}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols)


def read_idx_labels(path: str) -> np.ndarray:
    """Read an IDX1-ubyte label file and return shape (N,) uint8 array."""
    with open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} in {path}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale pixel values from [0, 255] to [0.0, 1.0]."""
    return images.astype(np.float64) / 255.0


def one_hot(labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """Convert integer labels to one-hot encoded rows."""
    ohe = np.zeros((labels.size, num_classes), dtype=np.float64)
    ohe[np.arange(labels.size), labels] = 1.0
    return ohe


def build_dataframe(images: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """
    Combine normalised pixel columns and label into a single DataFrame.
    Columns: label, pixel_0 … pixel_783
    """
    pixel_cols = [f"pixel_{i}" for i in range(images.shape[1])]
    df = pd.DataFrame(images, columns=pixel_cols)
    df.insert(0, "label", labels)
    return df


def load_and_preprocess():
    print("Loading raw MNIST files …")

    train_images_raw = read_idx_images(TRAIN_IMAGES)
    train_labels_raw = read_idx_labels(TRAIN_LABELS)
    test_images_raw  = read_idx_images(TEST_IMAGES)
    test_labels_raw  = read_idx_labels(TEST_LABELS)

    print(f"  Train images: {train_images_raw.shape}  labels: {train_labels_raw.shape}")
    print(f"  Test  images: {test_images_raw.shape}  labels: {test_labels_raw.shape}")

    train_images = normalize(train_images_raw)
    test_images  = normalize(test_images_raw)

    train_df = build_dataframe(train_images, train_labels_raw)
    test_df  = build_dataframe(test_images,  test_labels_raw)

    out_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_dir, exist_ok=True)

    train_path = os.path.join(out_dir, "train.csv")
    test_path  = os.path.join(out_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path,  index=False)
    print(f"\nSaved processed data:")
    print(f"  {train_path}  ({len(train_df)} rows)")
    print(f"  {test_path}   ({len(test_df)} rows)")

    # Also expose numpy arrays (used directly by the network later)
    X_train = train_df.drop(columns="label").to_numpy()          # (60000, 784)
    y_train = train_df["label"].to_numpy()                        # (60000,)
    X_test  = test_df.drop(columns="label").to_numpy()           # (10000, 784)
    y_test  = test_df["label"].to_numpy()                         # (10000,)

    print(f"\nArray shapes ready for the network:")
    print(f"  X_train {X_train.shape}  y_train {y_train.shape}")
    print(f"  X_test  {X_test.shape}   y_test  {y_test.shape}")
    print(f"  Pixel range: [{X_train.min():.1f}, {X_train.max():.1f}]")

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    load_and_preprocess()
