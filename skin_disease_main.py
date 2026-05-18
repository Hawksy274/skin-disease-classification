import os
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt

DATASET_DIR = "dataset"
OUTPUT_DIR = "outputs"
REPORT_DIR = "report"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def preprocess_image(img):
    img = cv2.resize(img, (512, 512))
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced


def segment_skin_region(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, kernel, iterations=2)
    mask1 = cv2.morphologyEx(mask1, cv2.MORPH_CLOSE, kernel, iterations=2)

    mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel, iterations=2)
    mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel, iterations=2)

    def largest_component_area(mask):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if num_labels <= 1:
            return 0, None, None
        largest_area = 0
        largest_label = 1
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > largest_area:
                largest_area = area
                largest_label = i
        largest_mask = np.zeros_like(mask)
        largest_mask[labels == largest_label] = 255
        contours, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) if contours else None
        return largest_area, largest_mask, contour

    a1, m1, c1 = largest_component_area(mask1)
    a2, m2, c2 = largest_component_area(mask2)

    if a1 >= a2:
        return m1, c1
    return m2, c2


def extract_features(img, mask, contour):
    x, y, w, h = cv2.boundingRect(contour)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    circularity = 0
    if perimeter > 0:
        circularity = (4 * np.pi * area) / (perimeter * perimeter)

    irregularity = 1 - circularity
    irregularity = float(np.clip(irregularity, 0, 1))

    roi_img = img[y:y+h, x:x+w]
    roi_mask = mask[y:y+h, x:x+w]

    lesion_pixels = roi_img[roi_mask > 0]
    if len(lesion_pixels) == 0:
        mean_bgr = (0, 0, 0)
        mean_gray = 0
    else:
        mean_bgr = tuple(np.mean(lesion_pixels, axis=0))
        roi_gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        mean_gray = float(np.mean(roi_gray[roi_mask > 0]))

    b, g, r = mean_bgr
    redness = max(0.0, (r - g) / 255.0)
    darkness = max(0.0, (255.0 - mean_gray) / 255.0)

    lesion_ratio = area / (img.shape[0] * img.shape[1])

    # simple symmetry estimate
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

    score = (
        35 * asymmetry +
        35 * irregularity +
        15 * redness +
        10 * darkness +
        5 * min(lesion_ratio * 10, 1.0)
    )
    score = float(np.clip(score, 0, 100))

    if score < 35:
        level = "Low"
    elif score < 65:
        level = "Moderate"
    else:
        level = "High"

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "irregularity": irregularity,
        "asymmetry": asymmetry,
        "redness": redness,
        "darkness": darkness,
        "lesion_ratio": lesion_ratio,
        "score": score,
        "level": level,
        "bbox": (x, y, w, h)
    }


def annotate_image(img, contour, features):
    out = img.copy()
    x, y, w, h = features["bbox"]
    cv2.drawContours(out, [contour], -1, (0, 255, 0), 2)
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)

    cv2.putText(out, f"Risk Score: {features['score']:.1f}/100", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(out, f"Risk Level: {features['level']}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


def process_image(image_path, category_name, output_base):
    img = cv2.imread(image_path)
    if img is None:
        return None

    original = cv2.resize(img, (512, 512))
    enhanced = preprocess_image(original)
    mask, contour = segment_skin_region(enhanced)

    if mask is None or contour is None:
        return None

    features = extract_features(enhanced, mask, contour)
    annotated = annotate_image(enhanced, contour, features)

    filename = os.path.splitext(os.path.basename(image_path))[0]
    cat_out_dir = os.path.join(output_base, category_name)
    os.makedirs(cat_out_dir, exist_ok=True)

    cv2.imwrite(os.path.join(cat_out_dir, f"{filename}_enhanced.png"), enhanced)
    cv2.imwrite(os.path.join(cat_out_dir, f"{filename}_mask.png"), mask)
    cv2.imwrite(os.path.join(cat_out_dir, f"{filename}_annotated.png"), annotated)

    return features, original, enhanced, mask, annotated


def save_csv(rows, csv_path):
    if not rows:
        return

    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    results = []

    for category in os.listdir(DATASET_DIR):
        category_path = os.path.join(DATASET_DIR, category)
        if not os.path.isdir(category_path):
            continue

        print(f"\nProcessing category: {category}")

        for file in os.listdir(category_path):
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(category_path, file)
            output = process_image(image_path, category, OUTPUT_DIR)

            if output is None:
                print(f"Skipped: {file}")
                continue

            features, original, enhanced, mask, annotated = output

            row = {
                "category": category,
                "file": file,
                "area": round(features["area"], 2),
                "perimeter": round(features["perimeter"], 2),
                "circularity": round(features["circularity"], 4),
                "irregularity": round(features["irregularity"], 4),
                "asymmetry": round(features["asymmetry"], 4),
                "redness": round(features["redness"], 4),
                "darkness": round(features["darkness"], 4),
                "lesion_ratio": round(features["lesion_ratio"], 4),
                "score": round(features["score"], 2),
                "level": features["level"]
            }
            results.append(row)

            print(f"Done: {file} | Score: {features['score']:.1f} | Level: {features['level']}")

    save_csv(results, os.path.join(REPORT_DIR, "analysis_summary.csv"))

    if results:
        print("\nAll images processed successfully.")
        print(f"CSV saved at: {os.path.join(REPORT_DIR, 'analysis_summary.csv')}")
    else:
        print("\nNo images were processed.")


if __name__ == "__main__":
    main()