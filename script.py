import serial
import cv2
import os
import time
import csv
import math
import queue
import subprocess
import threading
from collections import deque
from datetime import datetime
from deepface import DeepFace

# ---------------- CONFIG ----------------
SERIAL_PORT = 'COM3'
BAUD_RATE = 9600

DISTANCE_THRESHOLD = 80
EXIT_DISTANCE_THRESHOLD = 95

LIFT_THRESHOLD = 60
INSPECT_TIMEOUT = 10
EXIT_WAIT_TIMEOUT = 10
MIN_FRAMES_TO_SAVE = 15

STABLE_COUNT_REQUIRED = 3
WEIGHT_HISTORY_SIZE = 5

IDENTITY_HOLD_SECONDS = 15
MIN_LIFT_AGE_FOR_RETURN = 1.5
RETURN_STABLE_COUNT = 4

CAMERA_ON_SETTLE_SECONDS = 1.0

STABLE_WINDOW_SIZE = 10
STABLE_STD_THRESHOLD = 4.0
WEIGHT_MATCH_TOLERANCE = 25
MIN_SAMPLES_BEFORE_LEARN = 15

# --- NEW: distance smoothing/debounce ---
DISTANCE_HISTORY_SIZE = 5
DISTANCE_STABLE_COUNT_REQUIRED = 5   # consecutive smoothed samples needed to confirm exit/arrival

# --- NEW: rolling idle buffer (for RETURNED_AFTER_LOSS footage) ---
IDLE_BUFFER_SECONDS = 20            # keep this many seconds of recent frames while idle
IDLE_BUFFER_MAX_FRAMES = 200

KNOWN_FACES_DB = "known_faces"
FOOTAGE_DIR = "footage"
LOG_FILE = "event_log.csv"

FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"

FACE_MODEL_NAME = "Facenet512"
FACE_DETECTOR_BACKEND = "opencv"
FACE_DISTANCE_THRESHOLD = 0.40

PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
DETECT_FRAME_WIDTH = 320
DETECT_FRAME_HEIGHT = 240

FACE_RECOG_INTERVAL = 1.2
OUTPUT_FPS = 10.0

# ---------------- SETUP ----------------
os.makedirs(FOOTAGE_DIR, exist_ok=True)
os.makedirs(KNOWN_FACES_DB, exist_ok=True)

if not os.path.exists(FFMPEG_PATH):
    raise FileNotFoundError(f"ffmpeg not found at: {FFMPEG_PATH}")

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "tag", "person", "footage_path"])

ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- CAMERA THREAD ----------------
class LatestFrameCamera:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, PREVIEW_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PREVIEW_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.frame = None
        self.ret = False
        self.running = True
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = True
                    self.frame = frame.copy()
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()

# ---------------- FACE WORKER ----------------
class FaceWorker:
    def __init__(self):
        self.in_queue = queue.Queue(maxsize=1)
        self.out_lock = threading.Lock()
        self.latest_result = []
        self.running = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, frame):
        if self.in_queue.full():
            try:
                self.in_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.in_queue.put_nowait(frame.copy())
        except queue.Full:
            pass

    def get_latest(self):
        with self.out_lock:
            return [dict(item) for item in self.latest_result]

    def detect_faces(self, frame):
        small = cv2.resize(frame, (DETECT_FRAME_WIDTH, DETECT_FRAME_HEIGHT))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(45, 45)
        )

        sx = frame.shape[1] / DETECT_FRAME_WIDTH
        sy = frame.shape[0] / DETECT_FRAME_HEIGHT

        scaled = []
        for (x, y, w, h) in faces:
            scaled.append((int(x * sx), int(y * sy), int(w * sx), int(h * sy)))
        return scaled

    def recognize_single_face(self, face_crop):
        try:
            results = DeepFace.find(
                img_path=face_crop,
                db_path=KNOWN_FACES_DB,
                model_name=FACE_MODEL_NAME,
                detector_backend=FACE_DETECTOR_BACKEND,
                enforce_detection=False,
                silent=True
            )

            if len(results) > 0 and len(results[0]) > 0:
                df = results[0]
                distance_col = None

                for col in df.columns:
                    c = col.lower()
                    if "distance" in c or "cosine" in c or "euclidean" in c:
                        distance_col = col
                        break

                if distance_col is None:
                    return "Unknown"

                best_row = df.sort_values(by=distance_col).iloc[0]
                best_distance = float(best_row[distance_col])

                if best_distance <= FACE_DISTANCE_THRESHOLD:
                    identity = best_row["identity"]
                    return os.path.basename(os.path.dirname(identity))
        except Exception:
            pass

        return "Unknown"

    def run(self):
        while self.running:
            try:
                frame = self.in_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            face_results = []
            faces = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                pad = 20
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(frame.shape[1], x + w + pad)
                y2 = min(frame.shape[0], y + h + pad)
                face_crop = frame[y1:y2, x1:x2]
                name = self.recognize_single_face(face_crop)

                face_results.append({
                    "box": (x, y, w, h),
                    "name": name
                })

            with self.out_lock:
                self.latest_result = face_results

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)

# ---------------- HELPERS ----------------
def log_event(tag, person, path):
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().isoformat(), tag, person, path])

def get_primary_person(face_results):
    for item in face_results:
        if item["name"] != "Unknown":
            return item["name"]
    return "Unknown"

def convert_to_h264(raw_path, final_path):
    cmd = [
        FFMPEG_PATH,
        "-y",
        "-i", raw_path,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        final_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print("[FFMPEG ERROR]")
        print(result.stderr)
    return result.returncode == 0

def save_footage_timed(buffer_items, tag):
    if len(buffer_items) < MIN_FRAMES_TO_SAVE:
        print(f"[SKIPPED SAVE] Too few frames ({len(buffer_items)})")
        return None

    start_ts = buffer_items[0][0]
    end_ts = buffer_items[-1][0]
    duration = max(0.1, end_ts - start_ts)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = os.path.join(FOOTAGE_DIR, f"{tag}_{timestamp}_raw.avi")
    final_path = os.path.join(FOOTAGE_DIR, f"{tag}_{timestamp}.mp4")

    writer = cv2.VideoWriter(
        raw_path,
        cv2.VideoWriter_fourcc(*'MJPG'),
        OUTPUT_FPS,
        (PREVIEW_WIDTH, PREVIEW_HEIGHT)
    )

    output_frame_count = max(1, int(math.ceil(duration * OUTPUT_FPS)))
    src_index = 0

    for i in range(output_frame_count):
        target_time = start_ts + (i / OUTPUT_FPS)
        while src_index + 1 < len(buffer_items) and buffer_items[src_index + 1][0] <= target_time:
            src_index += 1
        writer.write(buffer_items[src_index][1])

    writer.release()

    ok = convert_to_h264(raw_path, final_path)
    if ok:
        try:
            os.remove(raw_path)
        except Exception:
            pass
        return final_path
    return raw_path

def std_dev(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return math.sqrt(var)

def reset_active_state():
    return {
        "state": "IDLE",
        "buffer_items": [],
        "baseline_weight": None,
        "camera_on_start_time": None,
        "lift_start_time": None,
        "confirmed_lift_drop": None,
        "max_drop_seen": 0,
        "pending_tag": None,
        "pending_person": None,
        "wait_for_exit_start": None,

        "event_person": "Unknown",
        "event_authorized": False,
        "event_person_last_seen": 0,

        "last_closed_tag": None,
        "last_closed_person": None,
        "last_closed_time": None
    }

# ---------------- START ----------------
cam = LatestFrameCamera(0)
face_worker = FaceWorker()

runtime = reset_active_state()
weight_history = deque(maxlen=WEIGHT_HISTORY_SIZE)

# --- NEW: distance smoothing ---
distance_history = deque(maxlen=DISTANCE_HISTORY_SIZE)
close_counter = 0   # consecutive smoothed "close" readings
far_counter = 0      # consecutive smoothed "far" readings

# --- NEW: rolling idle buffer for reconciliation footage ---
idle_buffer = deque(maxlen=IDLE_BUFFER_MAX_FRAMES)

stable_window = deque(maxlen=STABLE_WINDOW_SIZE)
EMPTY_PLATFORM_WEIGHT = None
PACKAGE_WEIGHT = None
samples_seen = 0

lift_counter = 0
return_counter = 0
exit_counter = 0
restore_counter = 0

last_face_submit = 0.0
face_results = []

print("System armed and monitoring...")

while True:
    ret, frame = cam.read()
    if not ret or frame is None:
        continue

    frame = cv2.flip(frame, 1)
    now = time.time()

    line = ser.readline().decode(errors="ignore").strip()
    if ',' not in line:
        continue

    try:
        raw_distance, weight = map(float, line.split(','))
    except ValueError:
        continue

    # ---- NEW: smooth the distance reading ----
    distance_history.append(raw_distance)
    distance = sum(distance_history) / len(distance_history)

    weight_history.append(weight)
    smooth_weight = sum(weight_history) / len(weight_history)

    samples_seen += 1
    stable_window.append(smooth_weight)
    is_settled = (
        len(stable_window) == STABLE_WINDOW_SIZE and
        std_dev(stable_window) < STABLE_STD_THRESHOLD and
        samples_seen >= MIN_SAMPLES_BEFORE_LEARN
    )

    if runtime["state"] == "IDLE" and is_settled:
        settled_value = sum(stable_window) / len(stable_window)
        if PACKAGE_WEIGHT is None or abs(settled_value - PACKAGE_WEIGHT) > WEIGHT_MATCH_TOLERANCE:
            if EMPTY_PLATFORM_WEIGHT is None or abs(settled_value - EMPTY_PLATFORM_WEIGHT) > 2:
                EMPTY_PLATFORM_WEIGHT = settled_value
                print(f"[CALIBRATED] Empty platform weight = {EMPTY_PLATFORM_WEIGHT:.1f}")

    if is_settled and EMPTY_PLATFORM_WEIGHT is not None:
        settled_value = sum(stable_window) / len(stable_window)
        if settled_value - EMPTY_PLATFORM_WEIGHT > LIFT_THRESHOLD * 0.5:
            if PACKAGE_WEIGHT is None or abs(settled_value - PACKAGE_WEIGHT) > WEIGHT_MATCH_TOLERANCE:
                PACKAGE_WEIGHT = settled_value
                print(f"[CALIBRATED] Package weight = {PACKAGE_WEIGHT:.1f}")

    if now - last_face_submit >= FACE_RECOG_INTERVAL:
        last_face_submit = now
        face_worker.submit(frame)
    face_results = face_worker.get_latest()

    live_primary_person = get_primary_person(face_results)

    if runtime["state"] in ["CAMERA_ON", "LIFTED", "WAIT_FOR_EXIT"]:
        if live_primary_person != "Unknown":
            runtime["event_person"] = live_primary_person
            runtime["event_authorized"] = True
            runtime["event_person_last_seen"] = now

    primary_person = live_primary_person

    baseline_weight = runtime["baseline_weight"]
    if baseline_weight is not None:
        weight_drop = baseline_weight - smooth_weight
    else:
        weight_drop = 0

    lifted_now = weight_drop > LIFT_THRESHOLD

    confirmed_lift_drop = runtime["confirmed_lift_drop"]

    if runtime["state"] == "LIFTED" and confirmed_lift_drop is not None:
        if weight_drop > runtime["max_drop_seen"]:
            runtime["max_drop_seen"] = weight_drop

    time_since_lift = (now - runtime["lift_start_time"]) if runtime["lift_start_time"] else 0
    lift_is_old_enough = time_since_lift >= MIN_LIFT_AGE_FOR_RETURN

    if PACKAGE_WEIGHT is not None:
        on_platform_now = abs(smooth_weight - PACKAGE_WEIGHT) < WEIGHT_MATCH_TOLERANCE
    else:
        on_platform_now = False

    if EMPTY_PLATFORM_WEIGHT is not None:
        off_platform_now = abs(smooth_weight - EMPTY_PLATFORM_WEIGHT) < WEIGHT_MATCH_TOLERANCE
    else:
        off_platform_now = False

    returned_now = on_platform_now and lift_is_old_enough
    restored_now = on_platform_now

    # ---- NEW: debounced distance-based flags ----
    is_close_now = distance < DISTANCE_THRESHOLD
    is_far_now = distance >= EXIT_DISTANCE_THRESHOLD

    close_counter = close_counter + 1 if is_close_now else 0
    far_counter = far_counter + 1 if is_far_now else 0

    confirmed_close = close_counter >= DISTANCE_STABLE_COUNT_REQUIRED
    confirmed_far = far_counter >= DISTANCE_STABLE_COUNT_REQUIRED

    lift_counter = lift_counter + 1 if lifted_now else 0
    return_counter = return_counter + 1 if returned_now else 0
    exit_counter = exit_counter + 1 if confirmed_far else 0
    restore_counter = restore_counter + 1 if restored_now else 0

    RETURN_REQUIRED = RETURN_STABLE_COUNT

    # ---- NEW: maintain rolling idle buffer while nothing active is happening ----
    if runtime["state"] == "IDLE":
        idle_buffer.append((now, frame.copy()))
        cutoff = now - IDLE_BUFFER_SECONDS
        while idle_buffer and idle_buffer[0][0] < cutoff:
            idle_buffer.popleft()

    # ---------- RETURNED AFTER LOSS DETECTION ----------
    if runtime["state"] == "IDLE":
        if runtime["last_closed_tag"] in ["THEFT", "AUTHORIZED_TAKEN"] and restore_counter >= STABLE_COUNT_REQUIRED:
            if runtime["last_closed_tag"] == "AUTHORIZED_TAKEN":
                new_tag = "AUTHORIZED_RETURNED_AFTER_LOSS"
                new_person = runtime["last_closed_person"]
            else:
                new_tag = "RETURNED_AFTER_LOSS"
                new_person = primary_person if primary_person != "Unknown" else "Unknown"

            # NEW: save footage from the idle buffer covering this reappearance
            footage_snapshot = list(idle_buffer)
            path = save_footage_timed(footage_snapshot, new_tag)

            log_event(new_tag, new_person, path if path else "")
            print(f"[RECONCILED] {new_tag} -> {path if path else '(no clip)'}")

            runtime["last_closed_tag"] = None
            runtime["last_closed_person"] = None
            runtime["last_closed_time"] = None
            restore_counter = 0
            idle_buffer.clear()

    # ---------- IDLE ----------
    if runtime["state"] == "IDLE":
        if confirmed_close:
            prev_closed = (runtime["last_closed_tag"], runtime["last_closed_person"], runtime["last_closed_time"])

            # NEW: carry over recent idle buffer frames so the event has lead-in footage
            carried_frames = list(idle_buffer)

            runtime = reset_active_state()
            runtime["last_closed_tag"], runtime["last_closed_person"], runtime["last_closed_time"] = prev_closed

            runtime["state"] = "CAMERA_ON"
            runtime["buffer_items"] = carried_frames + [(now, frame.copy())]
            runtime["baseline_weight"] = smooth_weight
            runtime["camera_on_start_time"] = now
            lift_counter = 0
            return_counter = 0
            exit_counter = 0
            close_counter = 0
            far_counter = 0
            idle_buffer.clear()
            print("[CAMERA ON] Person detected")

    # ---------- CAMERA_ON ----------
    elif runtime["state"] == "CAMERA_ON":
        runtime["buffer_items"].append((now, frame.copy()))

        if smooth_weight > runtime["baseline_weight"]:
            runtime["baseline_weight"] = smooth_weight
            weight_drop = runtime["baseline_weight"] - smooth_weight
            lifted_now = weight_drop > LIFT_THRESHOLD
            lift_counter = lift_counter + 1 if lifted_now else 0

        settled_gate = (now - runtime["camera_on_start_time"]) >= CAMERA_ON_SETTLE_SECONDS

        if settled_gate and lift_counter >= STABLE_COUNT_REQUIRED:
            runtime["state"] = "LIFTED"
            runtime["lift_start_time"] = now
            runtime["confirmed_lift_drop"] = weight_drop
            runtime["max_drop_seen"] = weight_drop
            lift_counter = 0
            return_counter = 0
            print(f"[LIFTED] Package removed, tracking... drop={runtime['confirmed_lift_drop']:.1f}")

        elif confirmed_far:
            runtime["state"] = "IDLE"
            runtime["buffer_items"] = []
            runtime["baseline_weight"] = None
            runtime["confirmed_lift_drop"] = None
            far_counter = 0
            print("[DISCARDED] No lift detected")

    # ---------- LIFTED ----------
    elif runtime["state"] == "LIFTED":
        runtime["buffer_items"].append((now, frame.copy()))
        elapsed = now - runtime["lift_start_time"]

        if return_counter >= RETURN_REQUIRED:
            if runtime["event_authorized"]:
                runtime["pending_tag"] = "AUTHORIZED_INSPECTED"
                runtime["pending_person"] = runtime["event_person"]
            else:
                runtime["pending_tag"] = "INSPECTED"
                runtime["pending_person"] = "Unknown"

            runtime["wait_for_exit_start"] = now
            runtime["state"] = "WAIT_FOR_EXIT"
            return_counter = 0
            exit_counter = 0
            print(f"[DECISION] {runtime['pending_tag']}, waiting for exit or re-lift...")

        elif elapsed > INSPECT_TIMEOUT:
            if runtime["event_authorized"]:
                runtime["pending_tag"] = "AUTHORIZED_TAKEN"
                runtime["pending_person"] = runtime["event_person"]
            else:
                runtime["pending_tag"] = "THEFT"
                runtime["pending_person"] = "Unknown"

            runtime["wait_for_exit_start"] = now
            runtime["state"] = "WAIT_FOR_EXIT"
            exit_counter = 0
            print(f"[DECISION] {runtime['pending_tag']}, waiting for exit...")

    # ---------- WAIT_FOR_EXIT ----------
    elif runtime["state"] == "WAIT_FOR_EXIT":
        runtime["buffer_items"].append((now, frame.copy()))
        exit_wait_elapsed = now - runtime["wait_for_exit_start"]

        if runtime["pending_tag"] in ["THEFT", "AUTHORIZED_TAKEN"] and return_counter >= RETURN_REQUIRED:
            if runtime["pending_tag"] == "AUTHORIZED_TAKEN":
                runtime["pending_tag"] = "AUTHORIZED_RETURNED_LATE"
                runtime["pending_person"] = runtime["event_person"]
            else:
                runtime["pending_tag"] = "RETURNED_LATE"

            return_counter = 0
            print(f"[UPDATED] Event changed to {runtime['pending_tag']}")

        if exit_counter >= STABLE_COUNT_REQUIRED:
            final_tag = runtime["pending_tag"] or "EVENT"
            final_person = runtime["pending_person"] or runtime["event_person"]

            print("[EXIT DETECTED] Saving footage...")
            path = save_footage_timed(runtime["buffer_items"], final_tag)
            if path is not None:
                log_event(final_tag, final_person, path)
                print(f"[SAVED] {final_tag} -> {path}")

            closed_tag, closed_person, closed_time = final_tag, final_person, now
            runtime = reset_active_state()
            runtime["last_closed_tag"] = closed_tag
            runtime["last_closed_person"] = closed_person
            runtime["last_closed_time"] = closed_time

            weight_history.clear()
            lift_counter = 0
            return_counter = 0
            exit_counter = 0
            close_counter = 0
            far_counter = 0
            idle_buffer.clear()
            print("[RESET] System back to IDLE")

        elif runtime["pending_tag"] in ["INSPECTED", "AUTHORIZED_INSPECTED"] and lift_counter >= STABLE_COUNT_REQUIRED:
            runtime["state"] = "LIFTED"
            runtime["lift_start_time"] = now
            runtime["confirmed_lift_drop"] = max(weight_drop, LIFT_THRESHOLD)
            runtime["max_drop_seen"] = runtime["confirmed_lift_drop"]
            runtime["pending_tag"] = None
            runtime["pending_person"] = None
            lift_counter = 0
            return_counter = 0
            print("[RE-LIFTED] Package picked up again before exit")

        elif exit_wait_elapsed > EXIT_WAIT_TIMEOUT:
            final_tag = runtime["pending_tag"] or "EVENT"
            final_person = runtime["pending_person"] or runtime["event_person"]

            print("[EXIT TIMEOUT] Saving footage anyway...")
            path = save_footage_timed(runtime["buffer_items"], final_tag)
            if path is not None:
                log_event(final_tag, final_person, path)
                print(f"[SAVED] {final_tag} -> {path}")

            closed_tag, closed_person, closed_time = final_tag, final_person, now
            runtime = reset_active_state()
            runtime["last_closed_tag"] = closed_tag
            runtime["last_closed_person"] = closed_person
            runtime["last_closed_time"] = closed_time

            weight_history.clear()
            lift_counter = 0
            return_counter = 0
            exit_counter = 0
            close_counter = 0
            far_counter = 0
            idle_buffer.clear()
            print("[RESET] Timeout reached, system back to IDLE")

    # ---------- OVERLAY ----------
    for item in face_results:
        x, y, w, h = item["box"]
        name = item["name"]
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.rectangle(frame, (x, y - 30), (x + w, y), color, -1)
        cv2.putText(frame, name, (x + 5, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    display_tag = runtime["pending_tag"] if runtime["pending_tag"] else "-"
    display_person = runtime["event_person"] if runtime["event_authorized"] else (primary_person or "-")
    ew = EMPTY_PLATFORM_WEIGHT if EMPTY_PLATFORM_WEIGHT is not None else 0
    pw = PACKAGE_WEIGHT if PACKAGE_WEIGHT is not None else 0

    cv2.putText(frame, f"State: {runtime['state']} | Dist: {distance:.0f} | W: {smooth_weight:.1f} | Drop: {weight_drop:.1f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

    cv2.putText(frame, f"EventPerson: {display_person} | Pending: {display_tag} | Empty: {ew:.1f} | Pkg: {pw:.1f}",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)

    cv2.imshow("Package Guard", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.stop()
face_worker.stop()
ser.close()
cv2.destroyAllWindows()