import cv2
import numpy as np

from skimage.feature import graycomatrix, graycoprops
from skimage.feature import local_binary_pattern


# ============================================================
# GLCM FEATURES
# ============================================================

def extract_glcm_features(gray):

    # Convert 256 gray levels to 32 levels
    gray_32 = (gray // 8).astype(np.uint8)

    distances = [1, 2, 3]

    angles = [
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    ]

    glcm = graycomatrix(
        gray_32,
        distances=distances,
        angles=angles,
        levels=32,
        symmetric=True,
        normed=True
    )

    features = []

    properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM"
    ]

    for property_name in properties:

        values = graycoprops(
            glcm,
            property_name
        )

        # Mean
        features.append(
            np.mean(values)
        )

        # Standard deviation
        features.append(
            np.std(values)
        )

    return features


# ============================================================
# LBP FEATURES
# ============================================================

def extract_lbp_features(gray):

    radius = 3

    points = 8 * radius

    lbp = local_binary_pattern(
        gray,
        points,
        radius,
        method="uniform"
    )

    number_of_bins = points + 2

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(
            0,
            number_of_bins + 1
        ),
        range=(
            0,
            number_of_bins
        )
    )

    histogram = histogram.astype(
        np.float32
    )

    histogram /= (
        histogram.sum() + 1e-7
    )

    return histogram.tolist()


# ============================================================
# COMPLETE FEATURE EXTRACTION
# ============================================================

def extract_features(image):

    
    # Convert to grayscale if necessary
    if len(image.shape) == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:

        gray = image

    # Histogram equalization
    gray = cv2.equalizeHist(
        gray
    )

    # Noise reduction
    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # GLCM
    glcm_features = extract_glcm_features(
        gray
    )

    # LBP
    lbp_features = extract_lbp_features(
        gray
    )

    # Combine features
    features = (
        glcm_features +
        lbp_features
    )

    return np.array(
        features,
        dtype=np.float32
    )