
import cv2
import easyocr
import numpy as np
import csv

from pathlib import Path
from ultralytics import YOLO


# ==============================
# Configuration
# ==============================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"

# Automatically find the image directory
IMAGE_DIRS = [
    BASE_DIR / "dataset" / "images",
    BASE_DIR / "images"
]

IMAGE_DIR = next(
    (path for path in IMAGE_DIRS if path.is_dir()),
    None
)

RESULT_DIR = BASE_DIR / "results"
PLATE_DIR = RESULT_DIR / "plates"
DETECTED_DIR = RESULT_DIR / "detected"

IMAGE_LIMIT = None
DETECTION_CONF = 0.25
OCR_MIN_CONF = 0.15

UPSCALE_FACTOR = 3

ALLOWED_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


# ==============================
# Create output directories
# ==============================

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLATE_DIR.mkdir(parents=True, exist_ok=True)
DETECTED_DIR.mkdir(parents=True, exist_ok=True)


# ==============================
# Helper functions
# ==============================

def read_image(image_path):

    data = np.fromfile(str(image_path), dtype=np.uint8)

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(image_path, image):

    extension = image_path.suffix

    success, encoded = cv2.imencode(extension, image)

    if success:
        encoded.tofile(str(image_path))

    return success


def preprocess_plate(plate):

    gray = cv2.cvtColor(
        plate,
        cv2.COLOR_BGR2GRAY
    )

    enlarged = cv2.resize(
        gray,
        None,
        fx=UPSCALE_FACTOR,
        fy=UPSCALE_FACTOR,
        interpolation=cv2.INTER_CUBIC
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(4, 4)
    )

    enhanced = clahe.apply(enlarged)

    return enhanced


def recognize_plate(reader, plate):

    processed = preprocess_plate(plate)

    results = reader.readtext(
        processed,
        detail=1,
        paragraph=False,
        allowlist=ALLOWED_CHARACTERS,
        decoder="greedy",
        batch_size=1,
        workers=0
    )

    valid_results = []

    for _, text, confidence in results:

        text = "".join(
            char for char in text.upper()
            if char.isalnum()
        )

        if text and confidence >= OCR_MIN_CONF:
            valid_results.append((text, confidence))

    valid_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    plate_number = "".join(
        text for text, _ in valid_results
    )

    average_confidence = (
        sum(conf for _, conf in valid_results)
        / len(valid_results)
        if valid_results else 0
    )

    return plate_number, average_confidence, processed


# ==============================
# Validate paths
# ==============================

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

if IMAGE_DIR is None:
    raise FileNotFoundError(
        "Image directory not found. "
        "Create either 'images' or 'dataset/images' "
        "beside this script."
    )


# ==============================
# Load models once
# ==============================

print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Loading EasyOCR model...")

reader = easyocr.Reader(
    ["en"],
    gpu=False,
    verbose=False
)

print("Models loaded successfully!")


# ==============================
# Collect images
# ==============================

supported_extensions = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}

image_files = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in supported_extensions
)

if IMAGE_LIMIT is not None:
    image_files = image_files[:IMAGE_LIMIT]

if not image_files:
    raise RuntimeError(
        f"No images found in: {IMAGE_DIR}"
    )

print(f"\nImage directory: {IMAGE_DIR}")
print(f"Images to process: {len(image_files)}")


# ==============================
# Main processing
# ==============================

csv_results = []

for index, image_path in enumerate(image_files, start=1):

    print(
        f"\n[{index}/{len(image_files)}] "
        f"Processing: {image_path.name}"
    )

    try:

        image = read_image(image_path)

        if image is None:
            print("Cannot read image. Skipping...")

            csv_results.append([
                image_path.name,
                "",
                0,
                "Cannot read image"
            ])

            continue

        # YOLO detection
        prediction = model.predict(
            source=image,
            conf=DETECTION_CONF,
            verbose=False
        )[0]

        boxes = prediction.boxes

        if boxes is None or len(boxes) == 0:

            print("License plate not detected.")

            csv_results.append([
                image_path.name,
                "",
                0,
                "Not detected"
            ])

            continue

        # Select highest confidence detection
        best_index = int(
            boxes.conf.argmax().item()
        )

        x1, y1, x2, y2 = (
            boxes.xyxy[best_index]
            .cpu()
            .numpy()
            .astype(int)
        )

        height, width = image.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        # Crop license plate
        plate = image[y1:y2, x1:x2]

        if plate.size == 0:

            print("Invalid plate crop.")

            csv_results.append([
                image_path.name,
                "",
                0,
                "Invalid crop"
            ])

            continue

        # OCR
        plate_number, ocr_confidence, processed = (
            recognize_plate(reader, plate)
        )

        if not plate_number:
            plate_number = "Not recognized"

        # Draw detection
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            plate_number,
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Save results
        save_image(
            DETECTED_DIR / f"{image_path.stem}_detected.jpg",
            image
        )

        save_image(
            PLATE_DIR / f"{image_path.stem}_plate.jpg",
            plate
        )

        save_image(
            PLATE_DIR / f"{image_path.stem}_processed.jpg",
            processed
        )

        status = (
            "Success"
            if plate_number != "Not recognized"
            else "OCR failed"
        )

        csv_results.append([
            image_path.name,
            plate_number,
            round(ocr_confidence, 4),
            status
        ])

        print(f"Plate: {plate_number}")
        print(f"OCR confidence: {ocr_confidence:.4f}")

    except Exception as error:

        print(f"Error processing {image_path.name}: {error}")

        csv_results.append([
            image_path.name,
            "",
            0,
            f"Error: {error}"
        ])


# ==============================
# Save CSV report
# ==============================

csv_path = RESULT_DIR / "anpr_results.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Plate Number",
        "OCR Confidence",
        "Status"
    ])

    writer.writerows(csv_results)


# ==============================
# Final report
# ==============================

successful = sum(
    1 for row in csv_results
    if row[3] == "Success"
)

print("\n========== FINAL REPORT ==========")

print(f"Total images: {len(image_files)}")
print(f"Processed: {len(csv_results)}")
print(f"Successful OCR: {successful}")
print(f"Failed or undetected: {len(csv_results) - successful}")

print(f"\nCSV report: {csv_path}")
print("ANPR PROCESSING COMPLETED!")
