import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "processed_dataset"

RESULTS_FOLDER = "classifier_comparison"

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


NUM_CLASSES = len(CLASS_NAMES)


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
    os.path.join(
        DATASET_PATH,
        "X.npy"
    ),
    allow_pickle=True
)

y = np.load(
    os.path.join(
        DATASET_PATH,
        "y.npy"
    ),
    allow_pickle=True
)


# Convert features to numeric
X = np.asarray(
    X,
    dtype=np.float32
)


print("Feature shape:", X.shape)
print("Label shape:", y.shape)

print("Feature dtype:", X.dtype)
print("Label dtype:", y.dtype)

print()


# ============================================================
# CHECK FEATURE COUNT
# ============================================================

if X.shape[1] != 38:

    raise ValueError(
        f"Expected 38 features, "
        f"but found {X.shape[1]} features."
    )


# ============================================================
# CHECK DATA
# ============================================================

if len(X) != len(y):

    raise ValueError(
        "Number of samples and labels are different."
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
    X_train.shape[0]
)

print(
    "Testing samples:",
    X_test.shape[0]
)

print()


# ============================================================
# DEFINE CLASSIFIERS
# ============================================================

classifiers = {


    # ========================================================
    # 1. SVM
    # ========================================================

    "SVM": Pipeline([

        (
            "scaler",

            StandardScaler()
        ),

        (
            "model",

            SVC(

                kernel="rbf",

                C=10,

                gamma="scale",

                probability=True,

                random_state=RANDOM_STATE
            )
        )

    ]),


    # ========================================================
    # 2. DECISION TREE
    # ========================================================

    "Decision Tree": Pipeline([

        (
            "scaler",

            StandardScaler()
        ),

        (
            "model",

            DecisionTreeClassifier(

                criterion="gini",

                max_depth=20,

                random_state=RANDOM_STATE
            )
        )

    ]),


    # ========================================================
    # 3. RANDOM FOREST
    # ========================================================

    "Random Forest": Pipeline([

        (
            "scaler",

            StandardScaler()
        ),

        (
            "model",

            RandomForestClassifier(

                n_estimators=200,

                max_depth=None,

                random_state=RANDOM_STATE,

                n_jobs=-1
            )
        )

    ]),


    # ========================================================
    # 4. ARTIFICIAL NEURAL NETWORK
    # ========================================================

    "Artificial Neural Network": Pipeline([

        (
            "scaler",

            StandardScaler()
        ),

        (
            "model",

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
}


# ============================================================
# STORAGE
# ============================================================

results = {}

predictions = {}

confusion_matrices = {}

classification_reports = {}


# ============================================================
# TRAIN ALL CLASSIFIERS
# ============================================================

for name, classifier in classifiers.items():

    print("=" * 60)

    print(
        f"TRAINING: {name}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    classifier.fit(

        X_train,

        y_train
    )


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    y_pred = classifier.predict(

        X_test
    )


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    accuracy = accuracy_score(

        y_test,

        y_pred
    )


    results[name] = accuracy

    predictions[name] = y_pred


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(

        y_test,

        y_pred,

        labels=CLASS_NAMES
    )

    confusion_matrices[name] = cm


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(

        y_test,

        y_pred,

        labels=CLASS_NAMES,

        target_names=CLASS_NAMES,

        digits=4,

        zero_division=0
    )

    classification_reports[name] = report


    # --------------------------------------------------------
    # PRINT RESULT
    # --------------------------------------------------------

    print(
        f"{name} Accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print()


# ============================================================
# PRINT ACCURACY COMPARISON
# ============================================================

print("=" * 60)
print("CLASSIFIER COMPARISON")
print("=" * 60)

for name, accuracy in results.items():

    print(
        f"{name:30s}: "
        f"{accuracy * 100:.2f}%"
    )

print()


# ============================================================
# INDIVIDUAL CONFUSION MATRIX FUNCTION
# ============================================================

def save_confusion_matrix(
    cm,
    classifier_name,
    filename
):

    plt.figure(
        figsize=(12, 10)
    )


    # --------------------------------------------------------
    # DISPLAY MATRIX
    # --------------------------------------------------------

    plt.imshow(
        cm
    )


    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    plt.title(
        f"{classifier_name} Confusion Matrix",
        fontsize=18,
        fontweight="bold"
    )


    # --------------------------------------------------------
    # COLOR BAR
    # --------------------------------------------------------

    plt.colorbar()


    # --------------------------------------------------------
    # X AXIS
    # --------------------------------------------------------

    plt.xticks(

        range(NUM_CLASSES),

        CLASS_NAMES,

        rotation=45,

        ha="right",

        fontsize=10
    )


    # --------------------------------------------------------
    # Y AXIS
    # --------------------------------------------------------

    plt.yticks(

        range(NUM_CLASSES),

        CLASS_NAMES,

        fontsize=10
    )


    # --------------------------------------------------------
    # AXIS LABELS
    # --------------------------------------------------------

    plt.xlabel(
        "Predicted Class",
        fontsize=13
    )

    plt.ylabel(
        "Actual Class",
        fontsize=13
    )


    # --------------------------------------------------------
    # ADD NUMERICAL VALUES
    # --------------------------------------------------------

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

            value = cm[i, j]

            plt.text(

                j,

                i,

                str(value),

                ha="center",

                va="center",

                fontsize=9,

                color="black"
            )


    # --------------------------------------------------------
    # LAYOUT
    # --------------------------------------------------------

    plt.tight_layout()


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    plt.savefig(

        filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# SAVE FOUR INDIVIDUAL CONFUSION MATRICES
# ============================================================

print("=" * 60)
print("SAVING INDIVIDUAL CONFUSION MATRICES")
print("=" * 60)


for index, (name, cm) in enumerate(

    confusion_matrices.items(),

    start=1

):

    safe_name = name.replace(
        " ",
        "_"
    )


    filename = os.path.join(

        RESULTS_FOLDER,

        f"{index:02d}_{safe_name}_confusion_matrix.png"
    )


    save_confusion_matrix(

        cm,

        name,

        filename
    )


    print(
        f"{name}: {filename}"
    )


print()


# ============================================================
# ACCURACY COMPARISON GRAPH
# ============================================================

print("=" * 60)
print("CREATING ACCURACY COMPARISON GRAPH")
print("=" * 60)


names = list(
    results.keys()
)


accuracies = [

    results[name] * 100

    for name in names
]


plt.figure(
    figsize=(10, 6)
)


plt.bar(

    names,

    accuracies
)


plt.title(
    "Classifier Accuracy Comparison",
    fontsize=16,
    fontweight="bold"
)


plt.xlabel(
    "Classifier"
)


plt.ylabel(
    "Accuracy (%)"
)


plt.xticks(
    rotation=20
)


plt.ylim(
    0,
    100
)


# Add accuracy values above bars

for i, value in enumerate(
    accuracies
):

    plt.text(

        i,

        value + 1,

        f"{value:.2f}%",

        ha="center",

        fontsize=10
    )


plt.tight_layout()


accuracy_path = os.path.join(

    RESULTS_FOLDER,

    "accuracy_comparison.png"
)


plt.savefig(

    accuracy_path,

    dpi=300,

    bbox_inches="tight"
)


plt.close()


print(
    "Accuracy graph saved:",
    accuracy_path
)

print()


# ============================================================
# COMBINED 4 CONFUSION MATRICES
# ============================================================

print("=" * 60)
print("CREATING COMBINED CONFUSION MATRICES")
print("=" * 60)


fig, axes = plt.subplots(

    2,

    2,

    figsize=(22, 19)
)


axes = axes.ravel()


for ax, (name, cm) in zip(

    axes,

    confusion_matrices.items()

):


    # --------------------------------------------------------
    # MATRIX
    # --------------------------------------------------------

    image = ax.imshow(
        cm
    )


    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    ax.set_title(

        name,

        fontsize=16,

        fontweight="bold"
    )


    # --------------------------------------------------------
    # AXES
    # --------------------------------------------------------

    ax.set_xticks(
        range(NUM_CLASSES)
    )

    ax.set_xticklabels(

        CLASS_NAMES,

        rotation=45,

        ha="right",

        fontsize=8
    )


    ax.set_yticks(
        range(NUM_CLASSES)
    )

    ax.set_yticklabels(

        CLASS_NAMES,

        fontsize=8
    )


    ax.set_xlabel(
        "Predicted Class",
        fontsize=10
    )

    ax.set_ylabel(
        "Actual Class",
        fontsize=10
    )


    # --------------------------------------------------------
    # ADD VALUES
    # --------------------------------------------------------

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

            value = cm[i, j]

            ax.text(

                j,

                i,

                str(value),

                ha="center",

                va="center",

                fontsize=7,

                color="black"
            )


    # --------------------------------------------------------
    # COLOR BAR
    # --------------------------------------------------------

    fig.colorbar(

        image,

        ax=ax,

        fraction=0.046,

        pad=0.04
    )


# ------------------------------------------------------------
# MAIN TITLE
# ------------------------------------------------------------

fig.suptitle(

    "Confusion Matrix Comparison",

    fontsize=22,

    fontweight="bold"
)


plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)


all_cm_path = os.path.join(

    RESULTS_FOLDER,

    "ALL_4_CONFUSION_MATRICES.png"
)


plt.savefig(

    all_cm_path,

    dpi=300,

    bbox_inches="tight"
)


plt.close()


print(
    "Combined confusion matrix saved:",
    all_cm_path
)

print()


# ============================================================
# SAVE COMPLETE RESULTS
# ============================================================

print("=" * 60)
print("SAVING COMPLETE RESULTS")
print("=" * 60)


results_file = os.path.join(

    RESULTS_FOLDER,

    "comparison_results.txt"
)


with open(

    results_file,

    "w"

) as file:


    file.write(
        "TEXTURE ANALYSIS AND CLASSIFICATION\n"
    )

    file.write(
        "CLASSIFIER COMPARISON\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )


    # --------------------------------------------------------
    # DATASET INFORMATION
    # --------------------------------------------------------

    file.write(
        "DATASET INFORMATION\n"
    )

    file.write(
        "-" * 60 + "\n"
    )

    file.write(
        f"Total samples       : {len(X)}\n"
    )

    file.write(
        f"Number of features  : {X.shape[1]}\n"
    )

    file.write(
        f"Number of classes   : {NUM_CLASSES}\n"
    )

    file.write(
        f"Training samples    : {len(X_train)}\n"
    )

    file.write(
        f"Testing samples     : {len(X_test)}\n\n"
    )


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    file.write(
        "ACCURACY COMPARISON\n"
    )

    file.write(
        "-" * 60 + "\n"
    )


    for name, accuracy in results.items():

        file.write(

            f"{name:30s}: "
            f"{accuracy * 100:.2f}%\n"
        )


    # --------------------------------------------------------
    # CLASSIFICATION REPORTS
    # --------------------------------------------------------

    for name, report in classification_reports.items():

        file.write(
            "\n\n"
        )

        file.write(
            "=" * 60 + "\n"
        )

        file.write(
            f"{name.upper()} CLASSIFICATION REPORT\n"
        )

        file.write(
            "=" * 60 + "\n"
        )

        file.write(
            report
        )


print(
    "Complete results saved:",
    results_file
)

print()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("=" * 60)
print("COMPARISON COMPLETED SUCCESSFULLY")
print("=" * 60)

print()

print("Models evaluated:")

print("1. SVM")

print("2. Decision Tree")

print("3. Random Forest")

print("4. Artificial Neural Network")

print()

print(
    "Output folder:",
    RESULTS_FOLDER
)

print()

print("Generated files:")

print(
    "01_SVM_confusion_matrix.png"
)

print(
    "02_Decision_Tree_confusion_matrix.png"
)

print(
    "03_Random_Forest_confusion_matrix.png"
)

print(
    "04_Artificial_Neural_Network_confusion_matrix.png"
)

print(
    "ALL_4_CONFUSION_MATRICES.png"
)

print(
    "accuracy_comparison.png"
)

print(
    "comparison_results.txt"
)

print()

print("=" * 60)