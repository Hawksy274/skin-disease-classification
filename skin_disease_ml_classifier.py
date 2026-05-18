import os
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# =========================
# CONFIG
# =========================
DATASET_DIR = "dataset"
MODEL_PATH = "skin_disease_model.pkl"
LABELS_PATH = "label_encoder.pkl"
REPORT_DIR = "report"
OUTPUT_DIR = "outputs"

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# IMAGE PROCESSING HELPERS
# =========================
def preprocess_image(img):
    """Resize and enhance image for consistent feature extraction."""
    img = cv2.resize(img, (256, 256))
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced


def segment_region(img):
    """Roughly segment the most prominent lesion-like region."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    for m in (mask1, mask2):
        m[:] = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=2)
        m[:] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)

    def largest_component(mask):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if num_labels <= 1:
            return None, None
        largest_label = 1
        largest_area = 0
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > largest_area:
                largest_area = area
                largest_label = i
        comp = np.zeros_like(mask)
        comp[labels == largest_label] = 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) if contours else None
        return comp, contour

    m1, c1 = largest_component(mask1)
    m2, c2 = largest_component(mask2)

    a1 = cv2.contourArea(c1) if c1 is not None else 0
    a2 = cv2.contourArea(c2) if c2 is not None else 0

    if a1 >= a2:
        return m1, c1
    return m2, c2


def extract_features(img):
    """Extract classical features from the image."""
    enhanced = preprocess_image(img)
    mask, contour = segment_region(enhanced)

    # Fallback if segmentation fails
    if mask is None or contour is None:
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        mask = np.ones_like(gray, dtype=np.uint8) * 255
        contour = np.array([[[0, 0]], [[255, 0]], [[255, 255]], [[0, 255]]], dtype=np.int32)

    x, y, w, h = cv2.boundingRect(contour)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    circularity = 0.0
    if perimeter > 0:
        circularity = float((4 * np.pi * area) / (perimeter * perimeter))

    irregularity = float(np.clip(1 - circularity, 0, 1))
    lesion_ratio = area / (img.shape[0] * img.shape[1])

    roi_img = enhanced[y:y+h, x:x+w]
    roi_mask = mask[y:y+h, x:x+w]

    lesion_pixels = roi_img[roi_mask > 0]
    if len(lesion_pixels) == 0:
        mean_bgr = np.array([0.0, 0.0, 0.0])
        mean_gray = 0.0
    else:
        mean_bgr = np.mean(lesion_pixels, axis=0)
        roi_gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        mean_gray = float(np.mean(roi_gray[roi_mask > 0]))

    b, g, r = mean_bgr
    redness = max(0.0, (r - g) / 255.0)
    darkness = max(0.0, (255.0 - mean_gray) / 255.0)

    # Simple asymmetry estimate
    asymmetry = 0.0
    if w > 10 and h > 10:
        left = roi_mask[:, :w // 2]
        right = roi_mask[:, w - (w // 2):]
        right_flip = cv2.flip(right, 1)
        min_w = min(left.shape[1], right_flip.shape[1])
        if min_w > 0:
            diff_lr = np.mean(np.abs(left[:, :min_w].astype(np.float32) - right_flip[:, :min_w].astype(np.float32))) / 255.0
        else:
            diff_lr = 0.0

        top = roi_mask[:h // 2, :]
        bottom = roi_mask[h - (h // 2):, :]
        bottom_flip = cv2.flip(bottom, 0)
        min_h = min(top.shape[0], bottom_flip.shape[0])
        if min_h > 0:
            diff_tb = np.mean(np.abs(top[:min_h, :].astype(np.float32) - bottom_flip[:min_h, :].astype(np.float32))) / 255.0
        else:
            diff_tb = 0.0

        asymmetry = (diff_lr + diff_tb) / 2.0

    # Texture via edge density
    edges = cv2.Canny(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY), 100, 200)
    edge_density = float(np.sum(edges > 0) / edges.size)

    # Color histogram summary (compact numerical features)
    hist_b = cv2.calcHist([enhanced], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([enhanced], [1], None, [16], [0, 256]).flatten()
    hist_r = cv2.calcHist([enhanced], [2], None, [16], [0, 256]).flatten()
    hist = np.concatenate([hist_b, hist_g, hist_r]).astype(np.float32)
    hist = hist / (hist.sum() + 1e-6)

    # A few stronger summary stats from histogram
    hist_mean = float(np.mean(hist))
    hist_std = float(np.std(hist))
    hist_max = float(np.max(hist))

    feature_vector = np.array([
        area,
        perimeter,
        circularity,
        irregularity,
        asymmetry,
        redness,
        darkness,
        lesion_ratio,
        edge_density,
        hist_mean,
        hist_std,
        hist_max,
    ], dtype=np.float32)

    return feature_vector, enhanced, mask, contour


# =========================
# DATA LOADING
# =========================
def load_dataset(dataset_dir=DATASET_DIR):
    X = []
    y = []
    paths = []

    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")

    for category in sorted(os.listdir(dataset_dir)):
        class_dir = os.path.join(dataset_dir, category)
        if not os.path.isdir(class_dir):
            continue

        for file in os.listdir(class_dir):
            if not file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            img_path = os.path.join(class_dir, file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            features, _, _, _ = extract_features(img)
            X.append(features)
            y.append(category)
            paths.append(img_path)

    return np.array(X), np.array(y), paths


# =========================
# TRAIN + EVALUATE
# =========================
def train_model():
    X, y, paths = load_dataset(DATASET_DIR)

    if len(X) < 8:
        raise ValueError("Not enough images found. Add more images to the dataset folder.")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Use a fixed split; with small data this is still only a demo project
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded if len(np.unique(y_encoded)) > 1 else None,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== Model Evaluation ===")
    print(f"Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))
    print("Confusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, LABELS_PATH)

    with open(os.path.join(REPORT_DIR, "model_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["accuracy", f"{acc:.4f}"])

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved label encoder to {LABELS_PATH}")
    print(f"Saved metrics to {os.path.join(REPORT_DIR, 'model_metrics.csv')}")

    return model, le


# =========================
# PREDICTION
# =========================
def predict_image(image_path):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        print("Model not found. Train the model first.")
        return

    model = joblib.load(MODEL_PATH)
    le = joblib.load(LABELS_PATH)

    img = cv2.imread(image_path)
    if img is None:
        print("Could not read image.")
        return

    features, enhanced, mask, contour = extract_features(img)
    pred_encoded = model.predict([features])[0]
    pred_label = le.inverse_transform([pred_encoded])[0]

    prob_text = ""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([features])[0]
        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        prob_text = f"Confidence: {confidence * 100:.2f}%"
    else:
        prob_text = "Confidence: N/A"

    annotated = enhanced.copy()
    cv2.drawContours(annotated, [contour], -1, (0, 255, 0), 2)
    x, y, w, h = cv2.boundingRect(contour)
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.putText(annotated, f"Predicted: {pred_label}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(annotated, prob_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    out_path = os.path.join(OUTPUT_DIR, "prediction_result.png")
    cv2.imwrite(out_path, annotated)

    print("\n=== Prediction Result ===")
    print(f"Predicted Disease: {pred_label}")
    print(prob_text)
    print(f"Saved result image to {out_path}")

    # Show images
    original_rgb = cv2.cvtColor(cv2.resize(img, (256, 256)), cv2.COLOR_BGR2RGB)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(original_rgb)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(enhanced_rgb)
    plt.title("Enhanced")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(annotated_rgb)
    plt.title("Prediction")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    print("1. Train model")
    print("2. Predict image")
    choice = input("Enter choice (1/2): ").strip()

    if choice == "1":
        train_model()
    elif choice == "2":
        image_path = input("Enter image path: ").strip().strip('"')
        predict_image(image_path)
    else:
        print("Invalid choice.")
