import os
import cv2
import numpy as np

from features import extract_features


# ============================================================
# SETTINGS
# ============================================================

INPUT_FOLDER = "textures"
OUTPUT_FOLDER = "processed_dataset"

PATCH_SIZE = 128
STEP = 128


# ============================================================
# TEXTURE CLASS NAMES
# ============================================================

TEXTURE_NAMES = {
    "01": "Grass",
    "02": "Bark",
    "03": "Straw",
    "04": "Herringbone",
    "05": "Wool",
    "06": "Leather",
    "07": "Sand",
    "08": "Water",
    "09": "Wood",
    "10": "Raffia",
    "11": "Pigskin",
    "12": "Brick",
    "13": "Plastic_Bubbles"
}


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# FIND BRODATZ IMAGES
# ============================================================

files = []

for filename in os.listdir(INPUT_FOLDER):

    if filename.lower().endswith(
        (".tif", ".tiff")
    ):

        # Ignore texture mosaics
        if filename.startswith("texmos"):
            continue

        # Only process files beginning with 1.
        if filename.startswith("1."):

            files.append(filename)


files.sort()


print()
print("================================")
print("BRODATZ TEXTURE DATASET")
print("================================")

print(
    "Brodatz images found:",
    len(files)
)


# ============================================================
# FEATURE AND LABEL LISTS
# ============================================================

X = []
y = []


# ============================================================
# PROCESS IMAGES
# ============================================================

for count, filename in enumerate(
    files,
    start=1
):

    image_path = os.path.join(
        INPUT_FOLDER,
        filename
    )

    print(
        f"Processing {count}/{len(files)}: {filename}"
    )


    # --------------------------------------------------------
    # Extract texture number
    #
    # Example:
    #
    # 1.1.01.tiff
    #       ^^
    #       texture number
    #
    # 1.2.01.tiff
    #       ^^
    #       same texture
    # --------------------------------------------------------

    parts = filename.split(".")

    if len(parts) < 4:

        print(
            "Skipping:",
            filename
        )

        continue


    texture_number = parts[2]


    if texture_number not in TEXTURE_NAMES:

        print(
            "Unknown texture:",
            filename
        )

        continue


    class_name = TEXTURE_NAMES[
        texture_number
    ]


    # --------------------------------------------------------
    # Read image
    # --------------------------------------------------------

    image = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )


    if image is None:

        print(
            "Could not read:",
            filename
        )

        continue


    height, width = image.shape


    # --------------------------------------------------------
    # Create patches
    # --------------------------------------------------------

    patch_count = 0


    for y_position in range(
        0,
        height - PATCH_SIZE + 1,
        STEP
    ):

        for x_position in range(
            0,
            width - PATCH_SIZE + 1,
            STEP
        ):

            patch = image[
                y_position:
                y_position + PATCH_SIZE,

                x_position:
                x_position + PATCH_SIZE
            ]


            # Extract GLCM + LBP
            feature_vector = extract_features(
                patch
            )


            X.append(
                feature_vector
            )

            y.append(
                class_name
            )


            patch_count += 1


    print(
        f"   Class: {class_name}"
    )

    print(
        f"   Patches: {patch_count}"
    )


# ============================================================
# CONVERT TO NUMPY ARRAYS
# ============================================================

X = np.array(
    X,
    dtype=np.float32
)

y = np.array(
    y
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("================================")
print("DATASET CREATION COMPLETE")
print("================================")

print(
    "Total samples:",
    len(X)
)

print(
    "Feature size:",
    X.shape[1]
)

print(
    "Number of classes:",
    len(np.unique(y))
)

print()
print("Class distribution:")

for class_name in TEXTURE_NAMES.values():

    count = np.sum(
        y == class_name
    )

    if count > 0:

        print(
            f"{class_name}: {count}"
        )


# ============================================================
# SAVE DATA
# ============================================================

np.save(
    os.path.join(
        OUTPUT_FOLDER,
        "X.npy"
    ),
    X
)

np.save(
    os.path.join(
        OUTPUT_FOLDER,
        "y.npy"
    ),
    y
)


print()
print("Saved successfully!")

print(
    "X.npy -> feature data"
)

print(
    "y.npy -> class labels"
)