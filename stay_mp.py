import os
import time
import math
import cv2
import mediapipe as mp

from pythonosc.udp_client import UDPClient
from pythonosc.osc_bundle_builder import OscBundleBuilder
from pythonosc.osc_message_builder import OscMessageBuilder

client = UDPClient("127.0.0.1", 8000)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("hand_landmarker.task not found")

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.7,
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

DRAW = True

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

HOLD_MS = 160
last = {
    "Left":  {"t": 0, "hand": None},
    "Right": {"t": 0, "hand": None},
}

present_state = {
    "Left": None,
    "Right": None,
}

pinch_down = {"Left": False, "Right": False}

PINCH_ON = 0.35
PINCH_OFF = 0.45


def dist2d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def add_present_to_bundle(bundle, label, is_present):
    prev = present_state[label]
    if is_present:
        curr = 1
    else:
        curr = 0

    if prev != curr:
        if label == "Left":
            addr = "/Lpresent"
        else:
            addr = "/Rpresent"
        msg = OscMessageBuilder(address=addr)
        msg.add_arg(curr)
        bundle.add_content(msg.build())
        present_state[label] = curr

open_state_cache = {
    "Left":  {"state": 1, "value": None},
    "Right": {"state": 1, "value": None},
}

OPEN_THRESHOLD = 0.60
CLOSE_THRESHOLD = 0.35
MOTION_THRESHOLD = 0.015


def clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def get_hand_open_value_normalized(hand_landmarks):
    palm = hand_landmarks[9]
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]

    scale = dist2d(wrist, middle_mcp) + 1e-6

    tip_ids = [4, 8, 12, 16, 20]

    total = 0.0
    for tip_id in tip_ids:
        total += dist2d(hand_landmarks[tip_id], palm) / scale

    return total


def get_open_amount(hand_landmarks):
    raw = get_hand_open_value_normalized(hand_landmarks)

    min_v = 2.0
    max_v = 5.0

    amount = (raw - min_v) / (max_v - min_v)
    amount = clamp(amount, 0.0, 1.0)

    return amount, raw


def classify_open_state(amount, prev_state):
    if prev_state == 0:
        if amount > OPEN_THRESHOLD:
            return 2
        return 0

    elif prev_state == 2:
        if amount < CLOSE_THRESHOLD:
            return 0
        return 2

    else:
        if amount > OPEN_THRESHOLD:
            return 2
        elif amount < CLOSE_THRESHOLD:
            return 0
        else:
            return 1


def get_open_motion(current_amount, previous_amount):
    if previous_amount is None:
        return 0

    diff = current_amount - previous_amount

    if diff > MOTION_THRESHOLD:
        return 1
    elif diff < -MOTION_THRESHOLD:
        return -1
    else:
        return 0


def add_open_close_to_bundle(bundle, label, hand_landmarks):
    prev_state = open_state_cache[label]["state"]
    prev_value = open_state_cache[label]["value"]

    amount, raw = get_open_amount(hand_landmarks)
    state = classify_open_state(amount, prev_state)
    motion = get_open_motion(amount, prev_value)

    open_state_cache[label]["state"] = state
    open_state_cache[label]["value"] = amount

    if label == "Left":
        addr_amount = "/LopenAmount"
        addr_state = "/LopenState"
        addr_motion = "/LopenMotion"
    else:
        addr_amount = "/RopenAmount"
        addr_state = "/RopenState"
        addr_motion = "/RopenMotion"

    msg = OscMessageBuilder(address=addr_amount)
    msg.add_arg(float(amount))
    bundle.add_content(msg.build())

    if state != prev_state:
        msg = OscMessageBuilder(address=addr_state)
        msg.add_arg(int(state))
        bundle.add_content(msg.build())

    msg = OscMessageBuilder(address=addr_motion)
    msg.add_arg(int(motion))
    bundle.add_content(msg.build())

    return amount, state, motion, raw

POS_ALPHA = 0.20
VEL_ALPHA = 0.15
ACC_ALPHA = 0.10

VEL_DEADBAND = 0.008
ACC_DEADBAND = 0.040

MIN_DT = 0.01

motion_cache = {
    "Left": {
        "t": None,

        "smooth_cx": None,
        "smooth_cy": None,
        "smooth_cz": None,

        "prev_cx": None,
        "prev_cy": None,
        "prev_cz": None,

        "vx": 0.0,
        "vy": 0.0,
        "vz": 0.0,
        "speed": 0.0,

        "prev_vx": 0.0,
        "prev_vy": 0.0,
        "prev_vz": 0.0,
        "prev_speed": 0.0,

        "ax": 0.0,
        "ay": 0.0,
        "az": 0.0,
        "accel": 0.0,
    },
    "Right": {
        "t": None,

        "smooth_cx": None,
        "smooth_cy": None,
        "smooth_cz": None,

        "prev_cx": None,
        "prev_cy": None,
        "prev_cz": None,

        "vx": 0.0,
        "vy": 0.0,
        "vz": 0.0,
        "speed": 0.0,

        "prev_vx": 0.0,
        "prev_vy": 0.0,
        "prev_vz": 0.0,
        "prev_speed": 0.0,

        "ax": 0.0,
        "ay": 0.0,
        "az": 0.0,
        "accel": 0.0,
    },
}


def apply_deadband(value, threshold):
    if abs(value) < threshold:
        return 0.0
    return value


def get_hand_center(hand_landmarks):
    n = len(hand_landmarks)
    if n == 0:
        return 0.0, 0.0, 0.0

    sx, sy, sz = 0.0, 0.0, 0.0
    for lm in hand_landmarks:
        sx += float(lm.x)
        sy += float(lm.y)
        sz += float(lm.z)

    return sx / n, sy / n, sz / n


def get_hand_motion(label, hand_landmarks, timestamp_ms):
    cache = motion_cache[label]

    cx, cy, cz = get_hand_center(hand_landmarks)

    prev_t = cache["t"]

    if prev_t is None:
        cache["t"] = timestamp_ms

        cache["smooth_cx"] = cx
        cache["smooth_cy"] = cy
        cache["smooth_cz"] = cz

        cache["prev_cx"] = cx
        cache["prev_cy"] = cy
        cache["prev_cz"] = cz

        cache["vx"] = 0.0
        cache["vy"] = 0.0
        cache["vz"] = 0.0
        cache["speed"] = 0.0

        cache["prev_vx"] = 0.0
        cache["prev_vy"] = 0.0
        cache["prev_vz"] = 0.0
        cache["prev_speed"] = 0.0

        cache["ax"] = 0.0
        cache["ay"] = 0.0
        cache["az"] = 0.0
        cache["accel"] = 0.0

        return 0.0, 0.0, 0.0, 0.0

    dt = (timestamp_ms - prev_t) / 1000.0
    dt = max(dt, MIN_DT)

    smooth_cx = POS_ALPHA * cx + (1.0 - POS_ALPHA) * cache["smooth_cx"]
    smooth_cy = POS_ALPHA * cy + (1.0 - POS_ALPHA) * cache["smooth_cy"]
    smooth_cz = POS_ALPHA * cz + (1.0 - POS_ALPHA) * cache["smooth_cz"]

    raw_vx = (smooth_cx - cache["prev_cx"]) / dt
    raw_vy = (smooth_cy - cache["prev_cy"]) / dt
    raw_vz = (smooth_cz - cache["prev_cz"]) / dt
    raw_speed = math.sqrt(raw_vx * raw_vx + raw_vy * raw_vy + raw_vz * raw_vz)

    smooth_vx = VEL_ALPHA * raw_vx + (1.0 - VEL_ALPHA) * cache["vx"]
    smooth_vy = VEL_ALPHA * raw_vy + (1.0 - VEL_ALPHA) * cache["vy"]
    smooth_vz = VEL_ALPHA * raw_vz + (1.0 - VEL_ALPHA) * cache["vz"]
    smooth_speed = VEL_ALPHA * raw_speed + (1.0 - VEL_ALPHA) * cache["speed"]

    smooth_vx = apply_deadband(smooth_vx, VEL_DEADBAND)
    smooth_vy = apply_deadband(smooth_vy, VEL_DEADBAND)
    smooth_vz = apply_deadband(smooth_vz, VEL_DEADBAND)
    smooth_speed = apply_deadband(smooth_speed, VEL_DEADBAND)

    raw_ax = (smooth_vx - cache["prev_vx"]) / dt
    raw_ay = (smooth_vy - cache["prev_vy"]) / dt
    raw_az = (smooth_vz - cache["prev_vz"]) / dt
    raw_accel = (smooth_speed - cache["prev_speed"]) / dt

    smooth_ax = ACC_ALPHA * raw_ax + (1.0 - ACC_ALPHA) * cache["ax"]
    smooth_ay = ACC_ALPHA * raw_ay + (1.0 - ACC_ALPHA) * cache["ay"]
    smooth_az = ACC_ALPHA * raw_az + (1.0 - ACC_ALPHA) * cache["az"]
    smooth_accel = ACC_ALPHA * raw_accel + (1.0 - ACC_ALPHA) * cache["accel"]

    smooth_ax = apply_deadband(smooth_ax, ACC_DEADBAND)
    smooth_ay = apply_deadband(smooth_ay, ACC_DEADBAND)
    smooth_az = apply_deadband(smooth_az, ACC_DEADBAND)
    smooth_accel = apply_deadband(smooth_accel, ACC_DEADBAND)

    cache["t"] = timestamp_ms

    cache["smooth_cx"] = smooth_cx
    cache["smooth_cy"] = smooth_cy
    cache["smooth_cz"] = smooth_cz

    cache["prev_cx"] = smooth_cx
    cache["prev_cy"] = smooth_cy
    cache["prev_cz"] = smooth_cz

    cache["prev_vx"] = smooth_vx
    cache["prev_vy"] = smooth_vy
    cache["prev_vz"] = smooth_vz
    cache["prev_speed"] = smooth_speed

    cache["vx"] = smooth_vx
    cache["vy"] = smooth_vy
    cache["vz"] = smooth_vz
    cache["speed"] = smooth_speed

    cache["ax"] = smooth_ax
    cache["ay"] = smooth_ay
    cache["az"] = smooth_az
    cache["accel"] = smooth_accel

    return raw_speed, smooth_speed, raw_accel, smooth_accel


def add_velocity_to_bundle(bundle, label, hand_landmarks, timestamp_ms):
    speed_raw, speed_smooth, _, _ = get_hand_motion(label, hand_landmarks, timestamp_ms)

    if label == "Left":
        addr = "/Lspeed"
    else:
        addr = "/Rspeed"
    msg = OscMessageBuilder(address=addr)
    msg.add_arg(float(speed_smooth))
    bundle.add_content(msg.build())

    return speed_raw, speed_smooth


def add_acceleration_to_bundle(bundle, label, hand_landmarks, timestamp_ms):
    _, _, accel_raw, accel_smooth = get_hand_motion(label, hand_landmarks, timestamp_ms)

    if label == "Left":
        addr = "/Laccel"
    else:
        addr = "/Raccel"
    msg = OscMessageBuilder(address=addr)
    msg.add_arg(float(accel_smooth))
    bundle.add_content(msg.build())

    return accel_raw, accel_smooth

GRID_ON = True
GRID_STEP_NORM = 0.1
GRID_ALPHA = 0.35
SHOW_CENTER_CROSS = True
SHOW_AXIS_LABELS = True


def draw_grid_overlay_norm(frame, step=0.1, alpha=0.35, show_cross=True, show_labels=True):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.40
    th = 1

    k = 0
    while True:
        t = k * step
        if t > 1.00001:
            break

        x = int(t * (w - 1))
        y = int(t * (h - 1))

        cv2.line(overlay, (x, 0), (x, h - 1), (120, 120, 120), 1)
        cv2.line(overlay, (0, y), (w - 1, y), (120, 120, 120), 1)

        if show_labels:
            label = f"{t:.1f}"
            (tw, thh), _ = cv2.getTextSize(label, font, fs, th)

            cv2.rectangle(overlay, (x + 2, 2), (x + 2 + tw + 4, 2 + thh + 6), (0, 0, 0), -1)
            cv2.putText(overlay, label, (x + 4, 2 + thh + 4), font, fs, (255, 255, 255), th)

            cv2.rectangle(overlay, (2, y + 2), (2 + tw + 4, y + 2 + thh + 6), (0, 0, 0), -1)
            cv2.putText(overlay, label, (4, y + thh + 4), font, fs, (255, 255, 255), th)

        k += 1

    if show_cross:
        cx, cy = w // 2, h // 2
        cv2.line(overlay, (cx, 0), (cx, h - 1), (180, 180, 180), 1)
        cv2.line(overlay, (0, cy), (w - 1, cy), (180, 180, 180), 1)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def add_landmarks_to_bundle(bundle, addr, hand_landmarks, w, h, frame=None):
    points = []

    for idx, lm in enumerate(hand_landmarks):
        x, y, z = float(lm.x), float(lm.y), float(lm.z)

        msg = OscMessageBuilder(address=addr)
        msg.add_arg(int(idx))
        msg.add_arg(x)
        msg.add_arg(y)
        msg.add_arg(z)
        bundle.add_content(msg.build())

        if frame is not None:
            cx, cy = int(x * w), int(y * h)
            points.append((cx, cy))
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

    if frame is not None and len(points) == 21:
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 0, 0), 1)

    return points


def add_pinch_trigger_to_bundle(bundle, label, hand_landmarks):
    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    index_mcp = hand_landmarks[5]
    pinky_mcp = hand_landmarks[17]

    palm = dist2d(index_mcp, pinky_mcp) + 1e-6

    ratio = dist2d(thumb_tip, index_tip) / palm

    was_down = pinch_down[label]
    is_down = was_down

    if (not was_down) and (ratio < PINCH_ON):
        is_down = True
    elif was_down and (ratio > PINCH_OFF):
        is_down = False

    pinch_down[label] = is_down

    if label == "Left":
        addr = "/LpinchTrig"
    else:
        addr = "/RpinchTrig"

    if is_down != was_down:
        msg = OscMessageBuilder(address=addr)
        if is_down:
            msg.add_arg(1)
        else:
            msg.add_arg(0)
        bundle.add_content(msg.build())

    if is_down:
        trig = 1
    else:
        trig = 0
    dz_norm = 0.0
    return ratio, dz_norm, trig


WIN = "MediaPipe Hands -> Max (/Lhand, /Rhand, pinch, open, speed, accel)"
cv2.namedWindow(WIN)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    if DRAW and GRID_ON:
        draw_grid_overlay_norm(
            frame,
            step=GRID_STEP_NORM,
            alpha=GRID_ALPHA,
            show_cross=SHOW_CENTER_CROSS,
            show_labels=SHOW_AXIS_LABELS
        )

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp_ms = int(time.time() * 1000)

    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    bundle = OscBundleBuilder(0)
    seen = []

    if result.hand_landmarks:
        for hand_index, hand in enumerate(result.hand_landmarks):
            label = None

            if result.handedness and len(result.handedness) > hand_index:
                label = result.handedness[hand_index][0].category_name

                if label == "Left":
                    label = "Right"
                elif label == "Right":
                    label = "Left"

            if label not in ("Left", "Right"):
                continue

            if label == "Left":
                addr = "/Lhand"
            else:
                addr = "/Rhand"
            seen.append(label)

            add_present_to_bundle(bundle, label, True)

            last[label]["t"] = timestamp_ms
            last[label]["hand"] = hand

            draw_frame = None
            if DRAW:
                draw_frame = frame
            pts = add_landmarks_to_bundle(bundle, addr, hand, w, h, draw_frame)

            ratio, dz_norm, trig = add_pinch_trigger_to_bundle(bundle, label, hand)

            open_amount, open_state, open_motion, open_raw = add_open_close_to_bundle(bundle, label, hand)

            speed_raw, speed_smooth, accel_raw, accel_smooth = get_hand_motion(label, hand, timestamp_ms)

            if label == "Left":
                addr_speed = "/Lspeed"
            else:
                addr_speed = "/Rspeed"
            msg = OscMessageBuilder(address=addr_speed)
            msg.add_arg(float(speed_smooth))
            bundle.add_content(msg.build())

            if label == "Left":
                addr_accel = "/Laccel"
            else:
                addr_accel = "/Raccel"
            msg = OscMessageBuilder(address=addr_accel)
            msg.add_arg(float(accel_smooth))
            bundle.add_content(msg.build())

            if DRAW and pts:
                wx, wy = pts[0]

                cv2.putText(
                    frame,
                    label,
                    (wx + 10, wy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"open {open_amount:.2f} state {open_state} motion {open_motion}",
                    (wx + 10, wy + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    frame,
                    f"speed {speed_smooth:.3f}",
                    (wx + 10, wy + 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    frame,
                    f"accel {accel_smooth:.3f}",
                    (wx + 10, wy + 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    frame,
                    f"pinch {trig} ratio {ratio:.2f}",
                    (wx + 10, wy + 78),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1
                )

    for label in ("Left", "Right"):
        if label in seen:
            continue

        add_present_to_bundle(bundle, label, False)

        cached = last[label]["hand"]
        dt = timestamp_ms - last[label]["t"]

        if cached is not None and dt <= HOLD_MS:
            if label == "Left":
                addr = "/Lhand"
            else:
                addr = "/Rhand"
            add_landmarks_to_bundle(bundle, addr, cached, w, h, None)

    client.send(bundle.build())

    cv2.imshow(WIN, frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

    elif key in (ord('g'), ord('G')):
        GRID_ON = not GRID_ON

    elif key in (ord('l'), ord('L')):
        SHOW_AXIS_LABELS = not SHOW_AXIS_LABELS

    elif key in (ord('c'), ord('C')):
        SHOW_CENTER_CROSS = not SHOW_CENTER_CROSS

cap.release()
cv2.destroyAllWindows()
