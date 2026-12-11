from ultralytics import YOLO
import cv2
import easyocr
import re
import numpy as np
import torch
from PIL import Image
from py_real_esrgan.model import RealESRGAN

# =========================
# INITIALIZATION
# =========================
reader = easyocr.Reader(['en'], gpu=False)

vehicle_model = YOLO("yolov8m.pt")
plate_model   = YOLO("bestlatest.pt")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Loading Real-ESRGAN on hardware target: {device}...")

# Global variable to control ESRGAN usage (can be toggled)
USE_ESRGAN_FOR_LIVE = True  # Set to False to disable for better performance

try:
    esrgan_model = RealESRGAN(device, scale=4)
    esrgan_model.load_weights('weights/RealESRGAN_x4.pth', download=True)
    print("✅ Real-ESRGAN loaded successfully")
except Exception as e:
    print(f"⚠️ Failed to load Real-ESRGAN: {e}")
    esrgan_model = None

# =========================
# JPJ CLASSES
# =========================
JPJ_CLASSES = {
    "Car":         {"jpj_class": "D / DA",      "category": "Private Vehicle"},
    "Motorcycle":  {"jpj_class": "B / B1 / B2", "category": "Private Vehicle"},
    "Bus":         {"jpj_class": "PSV",          "category": "Commercial Vehicle"},
    "Truck/Lorry": {"jpj_class": "E / GDL",     "category": "Commercial Vehicle"},
    "Van":         {"jpj_class": "D / GDL",     "category": "Private / Commercial Vehicle"},
    "Taxi":        {"jpj_class": "PSV",          "category": "Taxi / Public Service Vehicle"},
    "Unknown":     {"jpj_class": "Unknown",      "category": "Unknown"},
}

STATE_CODES = {
    'A': 'Perak', 'B': 'Selangor', 'C': 'Pahang', 'D': 'Kelantan', 'F': 'Putrajaya',
    'J': 'Johor', 'K': 'Kedah', 'L': 'Labuan', 'M': 'Melaka', 'N': 'Negeri Sembilan',
    'P': 'Pulau Pinang', 'Q': 'Sarawak', 'R': 'Perlis', 'S': 'Sabah',
    'T': 'Terengganu', 'V': 'Kuala Lumpur', 'W': 'Kuala Lumpur',
    'Z': 'Military', 'H': 'Taxi (PSV)'
}

TAXI_CODES = {
    "HW":  "Kuala Lumpur",
    "HWA": "Kuala Lumpur",
    "HB":  "Selangor",
    "HM":  "Melaka",
    "HJ":  "Johor",
    "HA":  "Perak",
    "HP":  "Pulau Pinang"
}

# =========================
# STATE DETECTION
# =========================
def get_state_from_plate(plate_text):
    if not plate_text or plate_text == "NOT CLEAR":
        return "Unknown"

    letters = re.sub(r'[^A-Z]', '', plate_text.upper())

    if not letters:
        return "Unknown"

    # =========================
    # TAXI PLATES
    # =========================

    if letters.startswith("HWA"):
        return "Taxi (Kuala Lumpur)"

    if len(letters) >= 2 and letters[:2] in TAXI_CODES:
        return f"Taxi ({TAXI_CODES[letters[:2]]})"

    # =========================
    # NORMAL JPJ PLATES
    # =========================

    if letters[0] in STATE_CODES:
        return STATE_CODES[letters[0]]

    return "Unknown"

def is_taxi_plate(plate_text):
    if not plate_text:
        return False

    text = plate_text.replace(" ", "").upper()

    taxi_prefixes = [
        "HW", "HWA",
        "HB",
        "HM",
        "HJ",
        "HA",
        "HP"
    ]

    return any(text.startswith(prefix) for prefix in taxi_prefixes)

# =========================
# IMAGE ENHANCEMENT (with performance logging)
# =========================
def enhance_plate(img, use_esrgan=True):
    """
    Plate enhancement optimized for EasyOCR.
    Keeps ESRGAN but avoids destroying characters.
    """

    if img is None or img.size == 0:
        return None

    start_time = time.time()

    gray = None


    # ==========================
    # ESRGAN UPSCALING
    # ==========================
    if use_esrgan and esrgan_model is not None:

        try:
            rgb_img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            pil_img = Image.fromarray(rgb_img)

            with torch.no_grad():
                upscaled_pil = esrgan_model.predict(pil_img)


            upscaled_arr = np.array(upscaled_pil)

            upscaled_bgr = cv2.cvtColor(
                upscaled_arr,
                cv2.COLOR_RGB2BGR
            )

            gray = cv2.cvtColor(
                upscaled_bgr,
                cv2.COLOR_BGR2GRAY
            )


            print(
                f"⚡ ESRGAN: {(time.time()-start_time)*1000:.1f}ms"
            )


        except Exception as e:

            print(
                f"ESRGAN failed: {e}"
            )

            gray = None



    # ==========================
    # FALLBACK UPSCALE
    # ==========================
    if gray is None:

        h,w = img.shape[:2]

        img = cv2.resize(
            img,
            (w*4,h*4),
            interpolation=cv2.INTER_CUBIC
        )

        gray=cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )



    # ==========================
    # DENOISE
    # ==========================

    gray=cv2.bilateralFilter(
        gray,
        7,
        50,
        50
    )



    # ==========================
    # CONTRAST
    # ==========================

    clahe=cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8,8)
    )

    gray=clahe.apply(gray)



    # ==========================
    # SHARPEN
    # ==========================

    blur=cv2.GaussianBlur(
        gray,
        (0,0),
        2
    )

    sharp=cv2.addWeighted(
        gray,
        1.4,
        blur,
        -0.4,
        0
    )



    # ==========================
    # IMPORTANT:
    # DO NOT OTSU THRESHOLD
    # ==========================
    #
    # EasyOCR performs better
    # with grayscale images.
    #

    return sharp

# =========================
# OCR
# =========================
def run_ocr(img):
    if img is None:
        return ""
    results = reader.readtext(
        img,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        detail=1,
        paragraph=False
    )
    text = "".join([r[1] for r in results]).upper()
    return re.sub(r'[^A-Z0-9]', '', text)

# =========================
# CLEAN PLATE
# =========================
def clean_plate(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if len(text) < 3:
        return "NOT CLEAR"
    if len(set(text)) <= 2:
        return "NOT CLEAR"
    match = re.match(r'^([A-Z]{1,3})(\d{1,4})([A-Z]{0,2})$', text)
    if not match:
        return "NOT CLEAR"
    return " ".join([g for g in match.groups() if g])

# =========================
# SCORE
# =========================
def score_plate(text):
    if text == "NOT CLEAR":
        return -999
    score = 0
    if re.match(r'^[A-Z]{1,3} \d{1,4}', text):
        score += 5
    if len(text.replace(" ", "")) >= 6:
        score += 2
    if re.search(r'\d', text):
        score += 2
    return score

# =========================
# VEHICLE TYPE — returns list of all detected vehicles with bounding boxes
# =========================
def detect_all_vehicles(img):
    results = vehicle_model(img, conf=0.35)
    vehicles = []

    for r in results:
        for box in r.boxes:
            cls        = int(box.cls[0])
            conf       = float(box.conf[0])
            class_name = vehicle_model.names[cls].lower()
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            mapped_type = None
            if any(x in class_name for x in ["car", "sedan", "suv", "mpv"]):
                mapped_type = "Car"
            elif "bus" in class_name:
                mapped_type = "Bus"
            elif any(x in class_name for x in ["truck", "lorry", "pickup"]):
                mapped_type = "Truck/Lorry"
            elif "van" in class_name:
                mapped_type = "Van"
            elif "motorcycle" in class_name or "bike" in class_name:
                mapped_type = "Motorcycle"

            if mapped_type is None:
                continue

            vehicles.append({
                "type": mapped_type,
                "conf": conf,
                "box":  (x1, y1, x2, y2)
            })

    return vehicles

# =========================
# MATCH PLATE TO NEAREST VEHICLE
# =========================
def match_plate_to_vehicle(plate_box, vehicles):
    px1, py1, px2, py2 = plate_box
    plate_cx = (px1 + px2) / 2
    plate_cy = (py1 + py2) / 2
    
    best_vehicle = None
    best_score = -1
    
    for v in vehicles:
        vx1, vy1, vx2, vy2 = v["box"]
        
        # Calculate overlap between plate and vehicle bounding boxes
        overlap_x1 = max(px1, vx1)
        overlap_y1 = max(py1, vy1)
        overlap_x2 = min(px2, vx2)
        overlap_y2 = min(py2, vy2)
        
        if overlap_x2 > overlap_x1 and overlap_y2 > overlap_y1:
            # There is overlap
            overlap_area = (overlap_x2 - overlap_x1) * (overlap_y2 - overlap_y1)
            plate_area = (px2 - px1) * (py2 - py1)
            
            # Calculate overlap ratio (what % of plate is inside vehicle)
            overlap_ratio = overlap_area / plate_area if plate_area > 0 else 0
            
            # Score combines overlap ratio AND vehicle confidence
            score = overlap_ratio * v["conf"]
            
            # If plate center is inside vehicle, add extra bonus
            if (vx1 <= plate_cx <= vx2 and vy1 <= plate_cy <= vy2):
                score += 0.3
            
            if score > best_score:
                best_score = score
                best_vehicle = v
    
    # If no overlap found, fall back to closest vehicle by center distance
    if best_vehicle is None and vehicles:
        margin = 50
        inside_vehicles = []
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v["box"]
            if (vx1 - margin <= plate_cx <= vx2 + margin and
                vy1 - margin <= plate_cy <= vy2 + margin):
                inside_vehicles.append(v)
        
        if inside_vehicles:
            best_vehicle = max(inside_vehicles, key=lambda v: v["conf"])
        else:
            best_vehicle = min(vehicles, key=lambda v: (
                ((plate_cx - (v["box"][0] + v["box"][2]) / 2) ** 2 +
                 (plate_cy - (v["box"][1] + v["box"][3]) / 2) ** 2) ** 0.5
            ))
    
    if best_vehicle:
        return best_vehicle["type"]
    
    return "Unknown"

# =========================
# MAIN DETECTION FUNCTION
# =========================
def detect_plate(image_path, use_esrgan=True):
    """
    Main detection function for both uploaded images and live camera.
    use_esrgan: Enable/disable Real-ESRGAN enhancement
    """
    img = cv2.imread(image_path)
    if img is None:
        return []

    h, w = img.shape[:2]
    if w > 1280:
        scale = 1280 / w
        img = cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    # Detect ALL vehicles first
    vehicles = detect_all_vehicles(img)

    print(f"[INFO] Vehicles detected: {[(v['type'], round(v['conf'],2)) for v in vehicles]}")

    plate_results = plate_model(img)

    detections = []
    seen_plates = set()

    for r in plate_results:
        if len(r.boxes) == 0:
            continue

        boxes = sorted(r.boxes, key=lambda x: float(x.conf[0]), reverse=True)

        for box in boxes:
            conf = float(box.conf[0])

            if conf < 0.25:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = img[y1:y2, x1:x2]

            # Apply enhancement (ESRGAN if enabled, else traditional)
            enhanced = enhance_plate(crop, use_esrgan=use_esrgan)

            raw_text = run_ocr(enhanced)
            cleaned = clean_plate(raw_text)

            print(f"OCR: {raw_text} -> {cleaned}")

            if cleaned == "NOT CLEAR":
                continue

            # Remove duplicates
            if cleaned in seen_plates:
                continue

            seen_plates.add(cleaned)

            # Vehicle type from YOLO vehicle detection
            vehicle_type = match_plate_to_vehicle((x1, y1, x2, y2), vehicles)
            state = get_state_from_plate(cleaned)

            # Default JPJ info
            jpj_info = JPJ_CLASSES.get(vehicle_type, JPJ_CLASSES["Unknown"])

            # Taxi plate override
            plate_compact = cleaned.replace(" ", "").upper()
            taxi_prefixes = {
                "HW": "Kuala Lumpur", "HWA": "Kuala Lumpur", "HB": "Selangor",
                "HM": "Melaka", "HJ": "Johor", "HA": "Perak", "HP": "Pulau Pinang"
            }

            taxi_state = None
            for prefix, taxi_location in taxi_prefixes.items():
                if plate_compact.startswith(prefix):
                    taxi_state = taxi_location
                    break

            if taxi_state:
                state = taxi_state
                jpj_info = {"jpj_class": "PSV", "category": "Taxi / Public Service Vehicle"}

            detections.append({
                "vehicle_type": vehicle_type,
                "jpj_class": jpj_info["jpj_class"],
                "category": jpj_info["category"],
                "state": state,
                "confidence": conf,
                "text": cleaned
            })

    return detections

# =========================
# HELPER: Process frame directly (for live camera)
# =========================
def detect_plate_from_frame(frame, use_esrgan=True):
    """
    Direct frame processing for live camera.
    Saves time by avoiding file I/O.
    """
    if frame is None:
        return []

    h, w = frame.shape[:2]
    if w > 1280:
        scale = 1280 / w
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Detect vehicles
    vehicles = detect_all_vehicles(frame)

    plate_results = plate_model(frame)

    detections = []
    seen_plates = set()

    for r in plate_results:
        if len(r.boxes) == 0:
            continue

        boxes = sorted(r.boxes, key=lambda x: float(x.conf[0]), reverse=True)

        for box in boxes:
            conf = float(box.conf[0])

            if conf < 0.25:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]

            # Apply enhancement
            enhanced = enhance_plate(crop, use_esrgan=use_esrgan)

            raw_text = run_ocr(enhanced)
            cleaned = clean_plate(raw_text)

            if cleaned == "NOT CLEAR" or cleaned in seen_plates:
                continue

            seen_plates.add(cleaned)

            vehicle_type = match_plate_to_vehicle((x1, y1, x2, y2), vehicles)
            state = get_state_from_plate(cleaned)

            jpj_info = JPJ_CLASSES.get(vehicle_type, JPJ_CLASSES["Unknown"])

            # Taxi plate override
            plate_compact = cleaned.replace(" ", "").upper()
            taxi_prefixes = {
                "HW": "Kuala Lumpur", "HWA": "Kuala Lumpur", "HB": "Selangor",
                "HM": "Melaka", "HJ": "Johor", "HA": "Perak", "HP": "Pulau Pinang"
            }

            for prefix, taxi_location in taxi_prefixes.items():
                if plate_compact.startswith(prefix):
                    state = taxi_location
                    jpj_info = {"jpj_class": "PSV", "category": "Taxi / Public Service Vehicle"}
                    break

            detections.append({
                "vehicle_type": vehicle_type,
                "jpj_class": jpj_info["jpj_class"],
                "category": jpj_info["category"],
                "state": state,
                "confidence": conf,
                "text": cleaned
            })

    return detections

# Add missing import
import time