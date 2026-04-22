# utils/feature_extractor.py
# Extracts simple numerical features from MRI images for ML models

import numpy as np
from PIL import Image
import cv2

# Tumor class labels used throughout the project
TUMOR_CLASSES = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

def preprocess_image(image_input, target_size=(64, 64)):
    """
    Accepts a PIL Image or file path, returns a normalized numpy array.
    Converts to grayscale and resizes to target_size.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("L")  # Grayscale
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("L")
    else:
        raise ValueError("image_input must be a file path or PIL Image")

    img = img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
    return arr


def extract_features(image_input):
    """
    Extracts a flat feature vector from the image for use in sklearn models.
    Features include:
    - Flattened pixel values (downsampled)
    - Statistical features: mean, std, min, max, median
    - Texture features: variance, skewness-like measure
    """
    arr = preprocess_image(image_input, target_size=(32, 32))  # Smaller for speed

    # Flatten pixels
    flat = arr.flatten()  # 1024 features

    # Statistical features
    stats = np.array([
        arr.mean(),
        arr.std(),
        arr.min(),
        arr.max(),
        np.median(arr),
        np.var(arr),
        np.percentile(arr, 25),
        np.percentile(arr, 75),
    ])

    # Region-based features: split image into 4 quadrants and get mean of each
    h, w = arr.shape
    quadrants = [
        arr[:h//2, :w//2].mean(),
        arr[:h//2, w//2:].mean(),
        arr[h//2:, :w//2].mean(),
        arr[h//2:, w//2:].mean(),
    ]
    quadrant_feats = np.array(quadrants)

    # Combine all features
    features = np.concatenate([flat, stats, quadrant_feats])
    return features


def generate_dummy_dataset(n_samples=300, seed=42):
    """
    Generates a synthetic dataset of (features, labels) to simulate MRI data.
    Creates distinct patterns per class so the model can learn something meaningful.
    Labels: 0=Glioma, 1=Meningioma, 2=Pituitary, 3=No Tumor
    """
    np.random.seed(seed)
    n_classes = len(TUMOR_CLASSES)
    samples_per_class = n_samples // n_classes

    X_list, y_list = [], []

    for class_idx in range(n_classes):
        for _ in range(samples_per_class):
            # Generate a 32x32 "image" with class-specific patterns
            base = np.random.rand(32, 32) * 0.3  # Background noise

            if class_idx == 0:  # Glioma — bright center blob
                cx, cy = 16, 16
                for i in range(32):
                    for j in range(32):
                        dist = np.sqrt((i - cx)**2 + (j - cy)**2)
                        if dist < 8:
                            base[i, j] += 0.7 - dist * 0.05
            elif class_idx == 1:  # Meningioma — ring pattern
                cx, cy = 16, 16
                for i in range(32):
                    for j in range(32):
                        dist = np.sqrt((i - cx)**2 + (j - cy)**2)
                        if 6 < dist < 12:
                            base[i, j] += 0.6
            elif class_idx == 2:  # Pituitary — small bright spot
                base[12:18, 12:18] += 0.8
            else:  # No Tumor — uniform low intensity
                base += 0.2

            base = np.clip(base, 0, 1)
            img = Image.fromarray((base * 255).astype(np.uint8))
            feats = extract_features(img)
            X_list.append(feats)
            y_list.append(class_idx)

    X = np.array(X_list)
    y = np.array(y_list)

    # Shuffle
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]
