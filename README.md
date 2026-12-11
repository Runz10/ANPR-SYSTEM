# Malaysian ANPR & Vehicle Recognition System

A Flask-based **Automatic Number Plate Recognition (ANPR)** and **Vehicle Recognition** web application tailored for Malaysian license plates and JPJ vehicle classifications. It supports both single-image uploads and live browser camera detection, backed by YOLOv8, Real-ESRGAN super-resolution, EasyOCR, and MySQL.

---

## Features

- **Image Upload Detection (`/`, `/upload`)**
  Upload `.png`, `.jpg`, or `.jpeg` images to detect vehicles and read license plates with confidence scores, vehicle types, JPJ license classes, categories, and registered Malaysian states.
- **Live Browser Camera Detection (`/camera`)**
  Streams camera snapshots asynchronously to the backend (`/browser_frame`), tracks live session detection counts, and polls for the latest detections (`/last_detection`).
- **AI Detection & Enhancement Pipeline (`detector.py`)**
  - **Vehicle Detection**: Uses YOLOv8 (`yolov8m.pt`) to classify vehicles (`Car`, `Motorcycle`, `Bus`, `Truck/Lorry`, `Van`) and spatially match each detected plate to its parent vehicle.
  - **Plate Localization**: Uses a custom-trained YOLO model (`bestlatest.pt`) to crop license plate regions.
  - **Super-Resolution & Preprocessing**: Enhances cropped plates with **Real-ESRGAN x4** (`weights/RealESRGAN_x4.pth`, with bicubic upscaling fallback), bilateral denoising, CLAHE contrast enhancement, and sharpening.
  - **OCR & Format Validation**: Uses **EasyOCR** (`en`) with alphanumeric filtering and Malaysian plate regex validation.
- **Malaysian JPJ & State Mapping**
  Automatically maps vehicle types to JPJ license classes (`D / DA`, `B / B1 / B2`, `PSV`, `E / GDL`, `D / GDL`) and identifies Malaysian states/territories (`A`–`W`, `Z` for Military, and taxi PSV prefixes `HW`, `HWA`, `HB`, `HM`, `HJ`, `HA`, `HP`).
- **Detection History & CSV Export (`/history`, `/export_csv`)**
  Search plates in real time (`/search_plate`), filter by vehicle type, state, or date, sort columns, edit existing records, bulk-archive entries, and export all detections to `detections.csv`.
- **Watchlist & Live Alerts (`/watchlist`, `/watchlist_alert`)**
  Register flagged plate numbers with reasons and trigger alerts when a watchlisted plate appears on the live camera feed.
- **30-Day Soft-Delete Archives (`/archives`)**
  Deleted records are moved to an archive table with a 30-day expiry window (`expires_on`), allowing restoration back to history, permanent deletion, and automatic daily cleanup.
- **Analytics Dashboard (`/analytics`)**
  Visualizes 7-day detection trends, vehicle type breakdowns, top 10 states, unique plate counts, and average OCR/plate detection confidence.

---

## Tech Stack

- **Backend**: Python, Flask, MySQL (`mysql-connector-python`)
- **AI / Computer Vision**: Ultralytics YOLOv8, PyTorch, OpenCV, EasyOCR, `py-real-esrgan` (Real-ESRGAN x4), Pillow, NumPy
- **Frontend**: HTML5, CSS3, Bootstrap 5.3, Bootstrap Icons, Jinja2 Templates

---

## Project Structure

```text
finalyearproject/
├── app.py                        # Flask server, routes, camera snapshot worker, archive cleanup
├── detector.py                   # YOLOv8 vehicle/plate detection, Real-ESRGAN, EasyOCR, JPJ/state logic
├── database.py                   # MySQL database connection helper
├── check_setup.py                # Quick environment verification script
├── export_openvino..py           # Export YOLOv8 vehicle & plate models to OpenVINO format
├── test_camera.py                # Standalone external webcam diagnostic server (index 1, 1280x720)
├── download_model.py             # Roboflow dataset/model download script
├── test.py                       # Roboflow inference test script
├── yolov8m.pt                    # Pretrained YOLOv8m vehicle detection weights
├── bestlatest.pt                 # Custom-trained license plate detection weights
├── weights/
│   └── RealESRGAN_x4.pth         # Real-ESRGAN 4x super-resolution weights
├── templates/
│   ├── index.html                # Home dashboard & upload form
│   ├── results.html              # Detection results view
│   ├── camera.html               # Live camera detection UI
│   ├── history.html              # Detection logs, filters, edit & export
│   ├── analytics.html            # Charts & summary metrics
│   ├── watchlist.html            # Watchlist management
│   └── archives.html             # Archived detections & restore/delete actions
└── static/
    └── uploads/                  # Uploaded images and captured camera snapshots
```

---

## Prerequisites

- **Python 3.9+** (with CUDA GPU optional; automatically falls back to CPU)
- **XAMPP** (or any MySQL / MariaDB server running on `localhost`)
- **Model Weights**: Ensure `yolov8m.pt`, `bestlatest.pt`, and `weights/RealESRGAN_x4.pth` are present in the project directory.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-github-repo-url>
cd <your-repo-folder>
```

### 2. Create & Activate a Virtual Environment (Recommended)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install flask mysql-connector-python ultralytics easyocr opencv-python torch pillow numpy py-real-esrgan
```

Verify core packages load properly:

```bash
python check_setup.py
```

### 4. Configure the MySQL Database

Start **MySQL** in XAMPP (or your local MySQL service) and create the `number_plate_db` database and tables:

```sql
CREATE DATABASE IF NOT EXISTS number_plate_db;
USE number_plate_db;

CREATE TABLE IF NOT EXISTS detections (
    id INT AUTO_INCREMENT PRIMARY KEY,
    plate_number VARCHAR(20) NOT NULL,
    vehicle_type VARCHAR(50) DEFAULT 'Unknown',
    jpj_class VARCHAR(50) DEFAULT 'Unknown',
    category VARCHAR(100) DEFAULT 'Unknown',
    state VARCHAR(100) DEFAULT 'Unknown',
    confidence FLOAT DEFAULT 0,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS watchlist (
    id INT AUTO_INCREMENT PRIMARY KEY,
    plate_number VARCHAR(20) NOT NULL UNIQUE,
    reason VARCHAR(255),
    added_on DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS archives (
    id INT AUTO_INCREMENT PRIMARY KEY,
    original_id INT,
    plate_number VARCHAR(20) NOT NULL,
    vehicle_type VARCHAR(50) DEFAULT 'Unknown',
    jpj_class VARCHAR(50) DEFAULT 'Unknown',
    category VARCHAR(100) DEFAULT 'Unknown',
    state VARCHAR(100) DEFAULT 'Unknown',
    confidence FLOAT DEFAULT 0,
    detected_at DATETIME,
    deleted_on DATETIME DEFAULT CURRENT_TIMESTAMP,
    expires_on DATETIME
);
```

By default, `database.py` connects using:
- **Host**: `localhost`
- **User**: `root`
- **Password**: `""` (empty)
- **Database**: `number_plate_db`

Update `database.py` if your MySQL credentials differ.

---

## Running the Application

Start the Flask server:

```bash
python app.py
```

Then open your browser at:

```text
http://127.0.0.1:5000
```

### Optional: Test External Webcam

To verify an external webcam independently before using live detection:

```bash
python test_camera.py
```

---

## Notes

- **Performance**: Real-ESRGAN runs on GPU (`cuda`) if available, or CPU otherwise. If Real-ESRGAN weights are unavailable or disabled, `enhance_plate` falls back to bicubic upscaling.
- **Large Model Files**: `.pt`, `.pth`, and OpenVINO `.bin` files are large binary weights; if pushing updates to GitHub, consider tracking them with **Git LFS** or excluding them via `.gitignore`.
