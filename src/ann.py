import os
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline


# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "processed_dataset"

MODEL_PATH = "ann_texture_model.pkl"

RESULTS_FOLDER = "ann_results"

RANDOM_STATE = 42


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "Grass",
    "Bark",
    "Straw",
    "Herringbone",
    "Wool",
    "Leather",
    "Sand",
    "Water",
    "Wood",
    "Raffia",
    "Pigskin",
    "Brick",
    "Plastic_Bubbles"
]


# ============================================================
# CREATE RESULTS FOLDER
# ============================================================

os.makedirs(
    RESULTS_FOLDER,
    exist_ok=True
)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

X = np.load(
    os.path.join(DATASET_PATH, "X.npy"),
    allow_pickle=True
)

y = np.load(
    os.path.join(DATASET_PATH, "y.npy"),
    allow_pickle=True
)

print("Feature shape:", X.shape)
print("Label shape:", y.shape)

print("X dtype:", X.dtype)
print("y dtype:", y.dtype)

print()


# ============================================================
# CONVERT FEATURES
# ============================================================

X = np.asarray(
    X,
    dtype=np.float32
)


# ============================================================
# CHECK FEATURES
# ============================================================

if X.shape[1] != 38:

    raise ValueError(
        f"Expected 38 features, "
        f"but found {X.shape[1]}"
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=RANDOM_STATE,

    stratify=y
)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples:",
    len(X_test)
)

print()


# ============================================================
# BUILD ANN
# ============================================================

print("=" * 60)
print("BUILDING ARTIFICIAL NEURAL NETWORK")
print("=" * 60)

ann_model = Pipeline([

    # --------------------------------------------------------
    # FEATURE SCALING
    # --------------------------------------------------------

    (
        "scaler",

        StandardScaler()
    ),

    # --------------------------------------------------------
    # ARTIFICIAL NEURAL NETWORK
    # --------------------------------------------------------

    (
        "ann",

        MLPClassifier(

            hidden_layer_sizes=(128, 64),

            activation="relu",

            solver="adam",

            alpha=0.0001,

            batch_size=32,

            learning_rate_init=0.001,

            max_iter=500,

            random_state=RANDOM_STATE,

            early_stopping=True,

            validation_fraction=0.20,

            n_iter_no_change=20
        )
    )
])


# ============================================================
# TRAIN ANN
# ============================================================

print("=" * 60)
print("TRAINING ARTIFICIAL NEURAL NETWORK")
print("=" * 60)

ann_model.fit(

    X_train,

    y_train
)

print("ANN training completed.")

print()


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(

    ann_model,

    MODEL_PATH
)

print(
    "ANN model saved as:",
    MODEL_PATH
)

print()


# ============================================================
# PREDICTION
# ============================================================

y_pred = ann_model.predict(

    X_test
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(

    y_test,

    y_pred
)

print("=" * 60)
print("ANN ACCURACY")
print("=" * 60)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print()


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("=" * 60)
print("ANN CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(

    y_test,

    y_pred,

    labels=CLASS_NAMES,

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0
)

print(report)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = os.path.join(

    RESULTS_FOLDER,

    "ann_classification_report.txt"
)

with open(

    report_path,

    "w"

) as file:

    file.write(
        "ARTIFICIAL NEURAL NETWORK RESULTS\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred,

    labels=CLASS_NAMES
)

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)

print()


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

plt.figure(

    figsize=(12, 10)
)

plt.imshow(cm)

plt.title(
    "Artificial Neural Network Confusion Matrix"
)

plt.colorbar()

plt.xticks(

    range(len(CLASS_NAMES)),

    CLASS_NAMES,

    rotation=90
)

plt.yticks(

    range(len(CLASS_NAMES)),

    CLASS_NAMES
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.tight_layout()


cm_path = os.path.join(

    RESULTS_FOLDER,

    "ann_confusion_matrix.png"
)

plt.savefig(

    cm_path,

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ============================================================
# FINAL INFORMATION
# ============================================================

print("=" * 60)
print("ANN TRAINING COMPLETED")
print("=" * 60)

print()

print(
    "Architecture:"
)

print(
    "38 Input Features"
)

print(
    "       ↓"
)

print(
    "Dense 128 + ReLU"
)

print(
    "       ↓"
)

print(
    "Dense 64 + ReLU"
)

print(
    "       ↓"
)

print(
    "13 Output Classes"
)

print()

print(
    f"ANN Accuracy: {accuracy * 100:.2f}%"
)

print()

print(
    "Model:",
    MODEL_PATH
)

print(
    "Report:",
    report_path
)

print(
    "Confusion Matrix:",
    cm_path
)