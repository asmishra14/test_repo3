import os
import cv2
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from collections import Counter
from skimage.feature import local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ============================================================
# CONFIG
# ============================================================

IMAGE_SIZE = (800, 600)

GRID_ROWS = 8
GRID_COLS = 8

CELL_WIDTH = 100
CELL_HEIGHT = 75

NUM_CLASSES = 11

TRAIN_IMAGE_FOLDER = "../Create Labels/static/dataset"

LABEL_CSV = "../Create Labels/outputs/labels.csv"

MODEL_PATH = "model_teamname.pkl"
MODEL_PATH_XGB = "model_teamname_xgb.pkl"


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_lbp_features(cell_img):

    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)

    radius = 1

    n_points = 8 * radius

    lbp = local_binary_pattern(
        gray,
        n_points,
        radius,
        method='uniform'
    )

    # Histogram
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_points + 3),
        range=(0, n_points + 2)
    )

    # Normalize histogram
    hist = hist.astype("float")

    hist /= (hist.sum() + 1e-6)

    return hist
  
def extract_hsv_histogram(cell_img):
    hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)

    # 16 bins for Hue is often cleaner than 32 to prevent lighting/tint overfitting
    h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    
    # Exclude or heavily reduce V-channel to stay invariant to stadium shadow lines
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256])

    # Normalize each channel individually so channel size doesn't skew feature weight
    h_hist /= (h_hist.sum() + 1e-6)
    s_hist /= (s_hist.sum() + 1e-6)
    v_hist /= (v_hist.sum() + 1e-6)

    return np.concatenate([h_hist.flatten(), s_hist.flatten(), v_hist.flatten()])
   


def extract_hog_features(cell_img):
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    
    # Resize patch internally to ensure consistent HOG array dimensions if cell sizes vary
    # A cell size of 100x75 means pixels_per_cell=(12, 12) or (8, 8) works beautifully
    features = hog(
        gray,
        orientations=8,            # Dropping to 8 bins reduces dimension comfortably
        pixels_per_cell=(16, 16),  # Larger cells yield a more robust, compact feature array
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    )
    # return features like mean, std, skewness of the HOG feature vector to further reduce dimensionality to 9 features
    mean = features.mean()
    median = np.median(features)
    mode = np.bincount(features.astype(int)).argmax() if features.size > 0 else 0
    
    std = features.std()
    min_ = features.min()
    max_ = features.max()
    
    skewness = ((features - mean) ** 3).mean() / (std ** 3 + 1e-6)
    kurtosis = ((features - mean) ** 4).mean() / (std ** 4 + 1e-6)
    range_ = features.max() - features.min()
    
    
    
    return np.array([mean, median, mode, std, min_, max_, skewness, kurtosis, range_])


def extract_orb_features(cell_img):

    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(
        nfeatures=32
    )

    keypoints, descriptors = orb.detectAndCompute(
        gray,
        None
    )

    # No descriptors found
    if descriptors is None:

        return np.zeros(32)

    # Mean descriptor
    mean_descriptor = descriptors.mean(axis=0)

    return mean_descriptor

def extract_color_moments(cell_img):
    hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)

    moments = []

    for i in range(3):  # For H, S, V channels

        channel = hsv[:, :, i]

        mean = channel.mean()
        stddev = channel.std()
        skewness = ((channel - mean) ** 3).mean() / (stddev ** 3 + 1e-6)

        moments.extend([mean, stddev, skewness])

    return np.array(moments)

from skimage.feature import graycomatrix, graycoprops

def extract_glcm_features(cell_img):
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    # Generate GLCM with a 1-pixel offset at 0 degrees
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    
    return np.array([contrast, correlation, energy, homogeneity], dtype=np.float64)

def extract_hu_moments(cell_img):
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    # Generate an edge contour baseline
    edges = cv2.Canny(gray, 50, 150)
    moments = cv2.moments(edges)
    hu_moments = cv2.HuMoments(moments).flatten()
    
    # Log-transform to handle exponential scaling variations safely
    hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-6)
    return hu_moments


# Canny thresholds. Fixed thresholds are brittle under varied stadium lighting,
# so by default we derive them from Otsu per cell; set False to use the fixed
# fallback below.
TEXT_ADAPTIVE_CANNY = True
_CANNY_LOW_FIXED = 100
_CANNY_HIGH_FIXED = 200

# Cheap "is this worth scoring as text?" gate. Real match photos contain
# boundary ads and scoreboards that look very text-like and cause false
# positives. A full player-vs-background gate (two-stage) is the robust fix; as
# a cheap stand-in we suppress text features on grass-dominant (pitch) cells.
# NOTE: this does NOT remove ad/scoreboard false positives
# Set False to disable.
TEXT_USE_GRASS_GATE = True
_GRASS_HUE_LO, _GRASS_HUE_HI = 35, 90      # OpenCV hue range [0, 180]
_GRASS_MIN_SAT = 40
_GRASS_DOMINANT_FRACTION = 0.5


def _canny_edges(gray: np.ndarray) -> np.ndarray:
    """Canny edges with Otsu-adaptive thresholds (robust to lighting)."""
    if TEXT_ADAPTIVE_CANNY:
        otsu_high, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high = max(1.0, float(otsu_high))
        low = 0.5 * high
        return cv2.Canny(gray, low, high)
    return cv2.Canny(gray, _CANNY_LOW_FIXED, _CANNY_HIGH_FIXED)


def _is_grass_dominant(cell_img: np.ndarray) -> bool:
    """Cheap gate: True when the cell is mostly green pitch (likely no jersey)."""
    hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)
    hue, sat = hsv[..., 0], hsv[..., 1]
    grass = (hue >= _GRASS_HUE_LO) & (hue <= _GRASS_HUE_HI) & (sat > _GRASS_MIN_SAT)
    return float(grass.mean()) > _GRASS_DOMINANT_FRACTION


def _mser_text_features(gray: np.ndarray) -> tuple[float, float, float]:
    """MSER blob stats with explicit population caps to prevent umr_sum overflow."""
    # Instantiating MSER with conservative limits to avoid region explosions
    mser = cv2.MSER_create(max_area=1000) 
    regions, _ = mser.detectRegions(gray)
    
    if not regions:
        return 0.0, 0.0, 0.0

    # SAFETY CAP: If it's a massive noise block, slice the first 200 regions.
    # Text logos on jerseys never have more than dozens of component regions.
    if len(regions) > 200:
        regions = regions[:200]

    areas, aspects = [], []
    for region in regions:
        # Prevent processing massive coordinate point arrays that overflow memory bounds
        if len(region) > 500:
            continue
            
        _, _, w, h = cv2.boundingRect(region)
        if h <= 0 or w <= 0:
            continue
        
        # Log-scale immediately to squeeze geometric exponential growth
        areas.append(np.log1p(float(w * h)))
        aspects.append(float(w) / float(h))
        
    if not areas:
        return float(len(regions)), 0.0, 0.0
        
    # Enforce float64 array creation explicitly before reduction sums
    arr_aspects = np.array(aspects, dtype=np.float64)
    arr_areas = np.array(areas, dtype=np.float64)
        
    return float(len(regions)), float(arr_aspects.mean()), float(arr_areas.std())


def _stroke_width_features(edges: np.ndarray) -> tuple[float, float]:
    """Stroke-width stats from distance transforms, protected against edge-noise overflow."""
    if not edges.any():
        return 0.0, 0.0
        
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    stroke = dist[dist > 0]
    
    if stroke.size == 0:
        return 0.0, 0.0
        
    # Clean up any lingering non-finite array components before calling reduction operations
    stroke = stroke[np.isfinite(stroke)].astype(np.float64)
    
    if stroke.size == 0:
        return 0.0, 0.0
        
    return float(stroke.mean()), float(stroke.std())


def _stroke_color_features(cell_img: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean HSV of edge (stroke) pixels -- the lettering color is a team cue.

    Returns zeros when there are no edge pixels.
    """
    mask = edges > 0
    if not mask.any():
        return np.zeros(3, dtype=np.float64)
    hsv = cv2.cvtColor(cell_img, cv2.COLOR_BGR2HSV)
    return hsv[mask].mean(axis=0).astype(np.float64)

# ------------------------------------------------------------
# Text-feature config
# ------------------------------------------------------------
# Toggle the 9-dim text block on/off. This is the knob for the ablation
# experiment (train/eval macro-F1 with vs. without the text block); the chosen
# value is recorded in the saved .npz so inference stays consistent.
INCLUDE_TEXT_FEATURES = True
TEXT_FEATURE_DIM = 9

_EPS = 1e-6

def _normalize_histogram(hist: np.ndarray) -> np.ndarray:
    """Return L1-normalized histogram with numerical stability."""
    hist = hist.astype(np.float64, copy=False)
    return hist / (hist.sum() + _EPS)


def _to_grayscale(cell_img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)

def extract_text_features(cell_img: np.ndarray) -> np.ndarray:
    if TEXT_USE_GRASS_GATE and _is_grass_dominant(cell_img):
        return np.zeros(TEXT_FEATURE_DIM, dtype=np.float64)

    gray = _to_grayscale(cell_img)
    edges = _canny_edges(gray)

    count, mean_aspect, std_area = _mser_text_features(gray)
    stroke_mean, stroke_std = _stroke_width_features(edges)
    
    # --- FIXED LINE ---
    # Convert matrix to float64 BEFORE calculating mean to avoid integer/float32 sum reduction limits
    edge_density = float(edges.astype(np.float64).mean()) / 255.0
    
    stroke_color = _stroke_color_features(cell_img, edges)

    return np.asarray(
        [count, mean_aspect, std_area, stroke_mean, stroke_std, edge_density,
         *stroke_color],
        dtype=np.float64,
    )

def extract_features(cell_img):
    hsv_features = extract_hsv_histogram(cell_img)
    color_moments = extract_color_moments(cell_img)
    #hog_features = extract_hog_features(cell_img)
    lbp_features = extract_lbp_features(cell_img)
    orb_features = extract_orb_features(cell_img)
    text_features = extract_text_features(cell_img) if INCLUDE_TEXT_FEATURES else np.zeros(TEXT_FEATURE_DIM, dtype=np.float64)
    hu_moments = extract_hu_moments(cell_img)
    glcm_features = extract_glcm_features(cell_img)
    
    
    return np.concatenate([
        hsv_features,
        color_moments,
        #hog_features,
        lbp_features,
        orb_features,
        text_features,
        hu_moments,
        glcm_features
        
    ])


# ============================================================
# GRID SPLITTING
# ============================================================

def split_into_grid(image):

    cells = []

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

            x1 = col * CELL_WIDTH
            y1 = row * CELL_HEIGHT

            x2 = x1 + CELL_WIDTH
            y2 = y1 + CELL_HEIGHT

            cell = image[y1:y2, x1:x2]

            cells.append(cell)

    return cells


# ============================================================
# DATASET CREATION
# ============================================================

# def build_dataset():

#     labels_df = pd.read_csv(LABEL_CSV)

#     X = []
#     y = []

#     for idx, row in labels_df.iterrows():

#         image_name = row["image"]

#         image_path = os.path.join(TRAIN_IMAGE_FOLDER, image_name)

#         image = cv2.imread(image_path)

#         if image is None:
#             print(f"Could not read {image_path}")
#             continue

#         image = cv2.resize(image, IMAGE_SIZE)

#         cells = split_into_grid(image)

#         for i in range(64):

#             cell = cells[i]

            
#             feature_vector = extract_features(cell).astype(np.float32)

#             label = row[f"c{i+1}"]

#             X.append(feature_vector)

#             y.append(label)

#         print(f"Processed {image_name}")

#     X = np.array(X)
#     y = np.array(y)
#     print(Counter(y))
    
#     # Visualize original distribution
#     plot_class_distribution(y, "Original Class Distribution")
    
#     return X, y


def build_dataset_v2():
    labels_df = pd.read_csv(LABEL_CSV)
    
    # ============================================================
    # STEP 1: SPLIT UNIQUE IMAGES FIRST (Prevents Leakage)
    # ============================================================
    unique_images = labels_df["image"].unique()
    
    # Split 80% train and 20% test at the raw image file name level
    train_imgs, test_imgs = train_test_split(
        unique_images, 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"Total Unique Images: {len(unique_images)}")
    print(f"Training Images: {len(train_imgs)} | Test Images: {len(test_imgs)}\n")
    
    #save train and test entire data for reference
    labels_df[labels_df["image"].isin(train_imgs)].to_csv("train_data.csv", index=False)
    labels_df[labels_df["image"].isin(test_imgs)].to_csv("test_data.csv", index=False)

    # Helper function to process a specific list of image names
    def process_image_list(image_names_list):
        X_list, y_list = [], []
        
        for img_name in image_names_list:
            # Filter the row for this specific image
            row = labels_df[labels_df["image"] == img_name].iloc[0]
            image_path = os.path.join(TRAIN_IMAGE_FOLDER, img_name)
            image = cv2.imread(image_path)
            
            if image is None:
                continue
                
            image = cv2.resize(image, IMAGE_SIZE)
            cells = split_into_grid(image)
            
            for i in range(64):
                feature_vector = extract_features(cells[i]).astype(np.float32)
                label = row[f"c{i+1}"]
                
                X_list.append(feature_vector)
                y_list.append(label)
                
        return np.array(X_list), np.array(y_list)

    # ============================================================
    # STEP 2: EXTRACT INDEPENDENT PARTITIONS
    # ============================================================
    print("Extracting features for Training split...")
    X_train_raw, y_train_raw = process_image_list(train_imgs)
    
    print("Extracting features for Test split...")
    X_test_raw, y_test_raw = process_image_list(test_imgs)

    # ============================================================
    # STEP 3: RESAMPLE ONLY THE TRAINING SET
    # ============================================================
    # (Apply your class-0 undersampling logic HERE on X_train_raw/y_train_raw only!)
    # NEVER downsample or modify the test set distribution, as it must reflect real-world data.
    
    return X_train_raw, y_train_raw, X_test_raw, y_test_raw

# ============================================================
# VISUALIZATION
# ============================================================

def plot_class_distribution(y, title="Class Distribution"):
    """
    Plot bar chart of class distribution
    """
    counter = Counter(y)
    classes = sorted(counter.keys())
    counts = [counter[c] for c in classes]
    
    plt.figure(figsize=(12, 5))
    plt.bar(classes, counts, color='steelblue', edgecolor='black')
    plt.xlabel('Class Label', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(classes)
    plt.grid(axis='y', alpha=0.3)
    
    # Add count labels on top of bars
    for i, count in enumerate(counts):
        plt.text(classes[i], count, str(count), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_").lower()}.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":

    # print("Building dataset...")

    # # Step 1: Load the raw master datasets completely ONCE
    # X_raw, y_raw = build_dataset() 
    
    # # ------------------------------------------------------------
    # # FIX: Loop cleanly using independent copies on every iteration
    # # ------------------------------------------------------------
    # for i in range(1000, 4001, 1000):
    #     print("\n" + "="*50)
    #     print(f"Executing Resampling Experiment for Class 0 size = {i}")
    #     print("="*50)
        
    #     # Reset local tracking arrays back to the original full baseline population
    #     zero_idx = np.where(y_raw == 0)[0]
        
    #     # Safety check: Ensure the population actually has enough samples
    #     if len(zero_idx) < i:
    #         print(f" Warning: Requested {i} samples of Class 0, but only {len(zero_idx)} exist. Taking all.")
    #         sampled_zero_idx = zero_idx
    #     else:
    #         sampled_zero_idx = np.random.choice(
    #             zero_idx,
    #             size=i,
    #             replace=False
    #         )

    #     final_idx = []
    #     final_idx.append(sampled_zero_idx)

    #     # Indices for non-zero team classes
    #     for label in range(1, NUM_CLASSES):
    #         label_idx = np.where(y_raw == label)[0]
    #         if len(label_idx) < 1000:
    #             print(f"Class {label} has only {len(label_idx)} samples, taking all.")
    #             final_idx.append(label_idx)
    #         else:
    #             sampled_label_idx = np.random.choice(
    #                 label_idx,
    #                 size=1000,
    #                 replace=False
    #             )
    #             final_idx.append(sampled_label_idx)

    #     # Concatenate all index segments cleanly
    #     final_idx = np.concatenate(final_idx)          
    
    #     # Create separate output arrays for this specific target run dimension
    #     X_resampled = X_raw[final_idx]
    #     y_resampled = y_raw[final_idx]

    #     print(f"Class counts for variant {i}:", Counter(y_resampled))
        
    #     # Visualize resampled distribution variant
    #     plot_class_distribution(y_resampled, f"Class Distribution After Resampling (Bg={i})")

    #     print(f"Dataset shape for variant {i}:", X_resampled.shape)
        
    #     # Save independent file slice
    #     output_filename = f"ipl_features_{i}.npz"
    #     np.savez_compressed(output_filename, X=X_resampled.astype(np.float32), y=y_resampled)
    #     print(f" Saved resampled dataset successfully to {output_filename}")
    
# for dataset v2, we will save train and test splits separately to prevent any accidental leakage during model training and evaluation.
    print("Building dataset with train/test split...")
    X_train, y_train, X_test, y_test = build_dataset_v2()
    
    print("Training set shape:", X_train.shape, y_train.shape)
    print("Test set shape:", X_test.shape, y_test.shape)
    
    # Visualize distributions
    plot_class_distribution(y_train, "Training Set Class Distribution (original)")
    plot_class_distribution(y_test, "Test Set Class Distribution (Original)")
    
    #make the dataset balanced by undersampling the majority class (class 0) in the training set only
    zero_idx = np.where(y_train == 0)[0]
    if len(zero_idx) < 2000:
        print(f" Warning: Requested 2000 samples of Class 0, but only {len(zero_idx)} exist. Taking all.")
        sampled_zero_idx = zero_idx
    else:
        sampled_zero_idx = np.random.choice(
            zero_idx,
            size=2000,
            replace=False
        )
    final_idx = []
    final_idx.append(sampled_zero_idx)
    for label in range(1, NUM_CLASSES):
        label_idx = np.where(y_train == label)[0]
        if len(label_idx) < 1000:
            print(f"Class {label} has only {len(label_idx)} samples, taking all.")
            final_idx.append(label_idx)
        else:
            sampled_label_idx = np.random.choice(
                label_idx,
                size=1000,
                replace=False
            )
            final_idx.append(sampled_label_idx)
    final_idx = np.concatenate(final_idx)
    X_train_resampled = X_train[final_idx]
    y_train_resampled = y_train[final_idx]
    print(f"Class counts for resampled training set:", Counter(y_train_resampled))
    plot_class_distribution(y_train_resampled, "Training Set Class Distribution (Resampled)")
    np.savez_compressed("ipl_features_train_resampled.npz", X=X_train_resampled.astype(np.float32), y=y_train_resampled)
    np.savez_compressed("ipl_features_test.npz", X=X_test.astype(np.float32), y=y_test)
    print(" Saved train and test datasets successfully to 'ipl_features_train_resampled.npz' and 'ipl_features_test.npz' respectively") 
                
    
    
