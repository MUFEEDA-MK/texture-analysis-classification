import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "processed_dataset"
MODEL_PATH = "random_forest_model.pkl"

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


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=RANDOM_STATE,

    stratify=y
)

print()
print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# RANDOM FOREST
# ============================================================

model = Pipeline([

    (
        "scaler",
        StandardScaler()
    ),

    (
        "random_forest",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 60)
print("TRAINING RANDOM FOREST")
print("=" * 60)

model.fit(
    X_train,
    y_train
)


# ============================================================
# PREDICTION
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print()
print("=" * 60)
print("RANDOM FOREST RESULTS")
print("=" * 60)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()

print(
    classification_report(
        y_test,
        y_pred,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASS_NAMES
)

print("Confusion Matrix:")
print(cm)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_PATH
)

print()
print("Model saved as:", MODEL_PATH)