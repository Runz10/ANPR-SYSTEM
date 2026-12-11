import os
import uuid
import threading
import time
import csv
import io
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, Response, jsonify
from detector import detect_plate
from database import get_db_connection


app = Flask(__name__)
app.secret_key = "fyp_secret_key_2026"

basedir = os.path.abspath(os.path.dirname(__file__))
app.config["UPLOAD_FOLDER"] = os.path.join(basedir, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

last_detections = []
session_detection_count = 0
watchlist_alert = None

camera_lock = threading.Lock()
detection_in_progress = False
camera_event_id = 0
latest_camera_event = {
    "id": 0,
    "detections": [],
    "image_name": None,
    "timestamp": None,
    "session_count": 0
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def auto_cleanup_archives():
    while True:
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM archives WHERE expires_on < NOW()")
            deleted = cursor.rowcount
            conn.commit()
            conn.close()

            if deleted > 0:
                print(f"[ARCHIVE] Removed {deleted} expired record(s).")

        except Exception as error:
            print(f"[ARCHIVE ERROR] {error}")

        time.sleep(86400)


threading.Thread(target=auto_cleanup_archives, daemon=True).start()


@app.route("/")
def index():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM detections WHERE DATE(timestamp) = CURDATE()")
    today_count = cursor.fetchone()[0]

    cursor.execute("""
        SELECT state, COUNT(*) AS count
        FROM detections
        WHERE DATE(timestamp) = CURDATE()
        GROUP BY state
        ORDER BY count DESC
        LIMIT 1
    """)
    row = cursor.fetchone()
    top_state = row[0] if row else "N/A"

    cursor.execute("""
        SELECT vehicle_type, COUNT(*) AS count
        FROM detections
        WHERE DATE(timestamp) = CURDATE()
        GROUP BY vehicle_type
        ORDER BY count DESC
        LIMIT 1
    """)
    row = cursor.fetchone()
    top_vehicle = row[0] if row else "N/A"

    cursor.execute("SELECT COUNT(*) FROM detections")
    total_count = cursor.fetchone()[0]

    conn.close()

    return render_template(
        "index.html",
        today_count=today_count,
        top_state=top_state,
        top_vehicle=top_vehicle,
        total_count=total_count
    )


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return redirect(url_for("index"))

    file = request.files["image"]

    if not file or not allowed_file(file.filename):
        return redirect(url_for("index"))

    extension = file.filename.rsplit(".", 1)[1].lower()
    image_name = f"{uuid.uuid4().hex}.{extension}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], image_name)
    file.save(filepath)

    try:
        detections = detect_plate(filepath, use_esrgan=True) or []
    except Exception as error:
        print(f"[UPLOAD AI ERROR] {error}")
        detections = []

    conn = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        for detection in detections:
            cursor.execute(
                """
                INSERT INTO detections
                (plate_number, vehicle_type, jpj_class, category, state, confidence)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    detection.get("text", "").upper(),
                    detection.get("vehicle_type", "Unknown"),
                    detection.get("jpj_class", "Unknown"),
                    detection.get("category", "Unknown"),
                    detection.get("state", "Unknown"),
                    round(float(detection.get("confidence", 0)), 2)
                )
            )

        conn.commit()

    except Exception as error:
        print(f"[DATABASE ERROR] {error}")

    finally:
        if conn:
            conn.close()

    return render_template(
        "results.html",
        image_name=image_name,
        detections=detections
    )


@app.route("/history")
def history():
    conn = get_db_connection()
    cursor = conn.cursor()

    search = request.args.get("search", "").strip()
    filter_type = request.args.get("vehicle_type", "").strip()
    filter_state = request.args.get("state", "").strip()
    filter_date = request.args.get("date", "").strip()
    sort_col = request.args.get("sort", "timestamp")
    sort_dir = request.args.get("dir", "desc")

    allowed_sorts = [
        "id", "plate_number", "vehicle_type",
        "state", "confidence", "timestamp"
    ]

    if sort_col not in allowed_sorts:
        sort_col = "timestamp"

    if sort_dir not in ["asc", "desc"]:
        sort_dir = "desc"

    query = """
        SELECT id, plate_number, vehicle_type, jpj_class,
               category, state, confidence, timestamp
        FROM detections
        WHERE 1=1
    """
    params = []

    if search:
        query += " AND plate_number LIKE %s"
        params.append(f"%{search}%")

    if filter_type:
        query += " AND vehicle_type = %s"
        params.append(filter_type)

    if filter_state:
        query += " AND state LIKE %s"
        params.append(f"%{filter_state}%")

    if filter_date:
        query += " AND DATE(timestamp) = %s"
        params.append(filter_date)

    query += f" ORDER BY {sort_col} {sort_dir}"

    cursor.execute(query, params)
    rows = cursor.fetchall()

    cursor.execute("SELECT DISTINCT vehicle_type FROM detections ORDER BY vehicle_type")
    vehicle_types = [row[0] for row in cursor.fetchall()]

    cursor.execute("SELECT DISTINCT state FROM detections ORDER BY state")
    states = [row[0] for row in cursor.fetchall()]

    cursor.execute("SELECT plate_number FROM watchlist")
    watchlist_plates = {row[0] for row in cursor.fetchall()}

    conn.close()

    return render_template(
        "history.html",
        data=rows,
        vehicle_types=vehicle_types,
        states=states,
        watchlist_plates=watchlist_plates,
        search=search,
        filter_type=filter_type,
        filter_state=filter_state,
        filter_date=filter_date,
        sort_col=sort_col,
        sort_dir=sort_dir
    )


@app.route("/edit/<int:id>", methods=["POST"])
def edit_record(id):
    conn = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE detections
            SET plate_number = %s,
                vehicle_type = %s,
                jpj_class = %s,
                category = %s,
                state = %s
            WHERE id = %s
            """,
            (
                request.form.get("plate", "").upper(),
                request.form.get("type"),
                request.form.get("jpj_class"),
                request.form.get("category"),
                request.form.get("state"),
                id
            )
        )

        conn.commit()

    except Exception as error:
        print(f"[UPDATE ERROR] {error}")

    finally:
        if conn:
            conn.close()

    return redirect(url_for("history"))


def archive_detection(cursor, detection_id):
    cursor.execute(
        """
        SELECT id, plate_number, vehicle_type, jpj_class,
               category, state, confidence, timestamp
        FROM detections
        WHERE id = %s
        """,
        (detection_id,)
    )

    row = cursor.fetchone()

    if not row:
        return False

    cursor.execute(
        """
        INSERT INTO archives
        (original_id, plate_number, vehicle_type, jpj_class, category,
         state, confidence, detected_at, deleted_on, expires_on)
        VALUES
        (%s, %s, %s, %s, %s, %s, %s, %s, NOW(),
         DATE_ADD(NOW(), INTERVAL 30 DAY))
        """,
        row
    )

    cursor.execute("DELETE FROM detections WHERE id = %s", (detection_id,))
    return True


@app.route("/delete/<int:id>")
def delete_record(id):
    conn = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        if archive_detection(cursor, id):
            conn.commit()

    except Exception as error:
        print(f"[DELETE ERROR] {error}")

    finally:
        if conn:
            conn.close()

    return redirect(url_for("history"))


@app.route("/delete_multiple", methods=["POST"])
def delete_multiple():
    ids = request.form.getlist("ids")
    conn = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        for detection_id in ids:
            archive_detection(cursor, detection_id)

        conn.commit()

    except Exception as error:
        print(f"[MULTI-DELETE ERROR] {error}")

    finally:
        if conn:
            conn.close()

    return redirect(url_for("history"))


@app.route("/export_csv")
def export_csv():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, plate_number, vehicle_type, jpj_class,
               category, state, confidence, timestamp
        FROM detections
        ORDER BY timestamp DESC
    """)

    rows = cursor.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "ID", "Plate Number", "Vehicle Type", "JPJ Class",
        "Category", "State", "Confidence", "Timestamp"
    ])

    writer.writerows(rows)

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=detections.csv"
        }
    )


@app.route("/search_plate")
def search_plate():
    query = request.args.get("q", "").strip().upper()

    if not query:
        return jsonify([])

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT plate_number, vehicle_type, state, timestamp
        FROM detections
        WHERE plate_number LIKE %s
        ORDER BY timestamp DESC
        LIMIT 10
        """,
        (f"%{query}%",)
    )

    rows = cursor.fetchall()
    conn.close()

    return jsonify([
        {
            "plate": row[0],
            "vehicle_type": row[1],
            "state": row[2],
            "timestamp": str(row[3])
        }
        for row in rows
    ])


@app.route("/analytics")
def analytics():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT DATE(timestamp), COUNT(*)
        FROM detections
        WHERE timestamp >= DATE_SUB(CURDATE(), INTERVAL 7 DAY)
        GROUP BY DATE(timestamp)
        ORDER BY DATE(timestamp)
    """)
    daily = cursor.fetchall()

    cursor.execute("""
        SELECT vehicle_type, COUNT(*)
        FROM detections
        GROUP BY vehicle_type
        ORDER BY COUNT(*) DESC
    """)
    vehicle_data = cursor.fetchall()

    cursor.execute("""
        SELECT state, COUNT(*)
        FROM detections
        GROUP BY state
        ORDER BY COUNT(*) DESC
        LIMIT 10
    """)
    state_data = cursor.fetchall()

    cursor.execute("SELECT COUNT(*) FROM detections")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM detections WHERE DATE(timestamp) = CURDATE()")
    today = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(DISTINCT plate_number) FROM detections")
    unique_plates = cursor.fetchone()[0]

    cursor.execute("SELECT confidence FROM detections WHERE confidence IS NOT NULL")
    confidences = [float(row[0]) for row in cursor.fetchall()]
    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences else 0
    )

    conn.close()

    return render_template(
        "analytics.html",
        daily_labels=[str(row[0]) for row in daily],
        daily_values=[row[1] for row in daily],
        vtype_labels=[row[0] for row in vehicle_data],
        vtype_values=[row[1] for row in vehicle_data],
        state_labels=[row[0] for row in state_data],
        state_values=[row[1] for row in state_data],
        total=total,
        today=today,
        unique_plates=unique_plates,
        average_confidence=average_confidence
    )


@app.route("/watchlist")
def watchlist():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, plate_number, reason, added_on
        FROM watchlist
        ORDER BY added_on DESC
    """)

    plates = cursor.fetchall()
    conn.close()

    return render_template("watchlist.html", plates=plates)


@app.route("/watchlist/add", methods=["POST"])
def watchlist_add():
    plate = request.form.get("plate", "").strip().upper()
    reason = request.form.get("reason", "").strip()

    if plate:
        conn = None

        try:
            conn = get_db_connection()
            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT IGNORE INTO watchlist (plate_number, reason)
                VALUES (%s, %s)
                """,
                (plate, reason)
            )

            conn.commit()

        except Exception as error:
            print(f"[WATCHLIST ERROR] {error}")

        finally:
            if conn:
                conn.close()

    return redirect(url_for("watchlist"))


@app.route("/watchlist/delete/<int:id>")
def watchlist_delete(id):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM watchlist WHERE id = %s", (id,))
    conn.commit()
    conn.close()

    return redirect(url_for("watchlist"))


@app.route('/archives')
def archives():
    conn = get_db_connection()
    cursor = conn.cursor()

    search = request.args.get('search', '').strip()

    query  = """
        SELECT id, original_id, plate_number, vehicle_type, jpj_class,
               category, state, confidence, detected_at, deleted_on, expires_on
        FROM archives WHERE 1=1
    """
    params = []

    if search:
        query += " AND plate_number LIKE %s"
        params.append(f"%{search}%")

    query += " ORDER BY deleted_on DESC"

    cursor.execute(query, params)
    rows = cursor.fetchall()

    cursor.execute("SELECT COUNT(*) FROM archives")
    total_archived = cursor.fetchone()[0]

    # Count expiring within 7 days
    cursor.execute("""
        SELECT COUNT(*) FROM archives
        WHERE expires_on <= DATE_ADD(NOW(), INTERVAL 7 DAY)
    """)
    expiring_soon = cursor.fetchone()[0]

    conn.close()
    return render_template('archives.html',
                           data=rows,
                           total_archived=total_archived,
                           expiring_soon=expiring_soon,
                           search=search,
                           now=datetime.now())


@app.route("/archives/restore/<int:id>")
def restore_archive(id):
    conn = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT plate_number, vehicle_type, jpj_class, category,
                   state, confidence, detected_at
            FROM archives
            WHERE id = %s
        """, (id,))

        row = cursor.fetchone()

        if row:
            cursor.execute("""
                INSERT INTO detections
                (plate_number, vehicle_type, jpj_class, category,
                 state, confidence, timestamp)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, row)

            cursor.execute("DELETE FROM archives WHERE id = %s", (id,))
            conn.commit()

    except Exception as error:
        print(f"[RESTORE ERROR] {error}")

    finally:
        if conn:
            conn.close()

    return redirect(url_for("archives"))


@app.route("/archives/delete/<int:id>")
def archive_permanent_delete(id):
    conn = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM archives WHERE id = %s", (id,))
        conn.commit()

    except Exception as error:
        print(f"[ARCHIVE DELETE ERROR] {error}")

    finally:
        if conn:
            conn.close()

    return redirect(url_for("archives"))


def process_browser_snapshot(filepath, image_name):
    global last_detections
    global session_detection_count
    global watchlist_alert
    global detection_in_progress
    global camera_event_id
    global latest_camera_event

    conn = None

    try:
        print(f"[AI] Processing frame: {image_name}")

        detections = detect_plate(filepath, use_esrgan=True) or []

        if not detections:
            print("[AI] No plate detected.")
            return

        conn = get_db_connection()
        cursor = conn.cursor()
        formatted_detections = []

        for detection in detections:
            plate = str(detection.get("text", "")).strip().upper()

            if not plate:
                continue

            vehicle_type = detection.get("vehicle_type", "Unknown")
            jpj_class = detection.get("jpj_class", "Unknown")
            category = detection.get("category", "Unknown")
            state = detection.get("state", "Unknown")
            confidence = float(detection.get("confidence", 0))

            cursor.execute("""
                INSERT INTO detections
                (plate_number, vehicle_type, jpj_class, category, state, confidence)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                plate,
                vehicle_type,
                jpj_class,
                category,
                state,
                round(confidence, 2)
            ))

            cursor.execute(
                "SELECT reason FROM watchlist WHERE plate_number = %s",
                (plate,)
            )

            watchlist_row = cursor.fetchone()
            is_watchlist = watchlist_row is not None

            if is_watchlist:
                watchlist_alert = {
                    "plate": plate,
                    "reason": watchlist_row[0] or "Watchlist match detected",
                    "time": datetime.now().strftime("%I:%M:%S %p")
                }

            session_detection_count += 1

            formatted_detections.append({
                "plate": plate,
                "vehicle_type": vehicle_type,
                "jpj_class": jpj_class,
                "category": category,
                "state": state,
                "conf": confidence,
                "is_watchlist": is_watchlist
            })

        conn.commit()

        if formatted_detections:
            camera_event_id += 1
            timestamp = datetime.now().strftime("%I:%M:%S %p")

            last_detections = formatted_detections
            latest_camera_event = {
                "id": camera_event_id,
                "detections": formatted_detections,
                "image_name": image_name,
                "timestamp": timestamp,
                "session_count": session_detection_count
            }

    except Exception as error:
        print(f"[AI ERROR] {error}")

    finally:
        if conn:
            conn.close()

        with camera_lock:
            detection_in_progress = False


@app.route("/camera")
def camera():
    return render_template("camera.html")


@app.route("/browser_frame", methods=["POST"])
def browser_frame():
    global detection_in_progress

    image = request.files.get("image")

    if not image:
        return jsonify({
            "accepted": False,
            "error": "No image received"
        }), 400

    with camera_lock:
        if detection_in_progress:
            return jsonify({
                "accepted": False,
                "busy": True
            }), 202

        detection_in_progress = True

    try:
        image_name = f"camera_{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], image_name)
        image.save(filepath)

        threading.Thread(
            target=process_browser_snapshot,
            args=(filepath, image_name),
            daemon=True
        ).start()

        return jsonify({"accepted": True})

    except Exception as error:
        with camera_lock:
            detection_in_progress = False

        print(f"[CAMERA ERROR] {error}")

        return jsonify({
            "accepted": False,
            "error": str(error)
        }), 500


@app.route("/last_detection")
def last_detection():
    return jsonify(latest_camera_event)


@app.route("/watchlist_alert")
def get_watchlist_alert():
    global watchlist_alert

    if watchlist_alert:
        alert = watchlist_alert.copy()
        watchlist_alert = None
        return jsonify(alert)

    return jsonify(None)


if __name__ == "__main__":
    app.run(debug=True, threaded=True, use_reloader=False)