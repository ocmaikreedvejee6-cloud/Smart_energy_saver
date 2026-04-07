from ultralytics import YOLO
import cv2
import RPi.GPIO as GPIO
import time
import config

# ---------------- GPIO SETUP ----------------
GPIO.setmode(GPIO.BCM)
GPIO.setup(config.RELAY_1_PIN, GPIO.OUT)
GPIO.setup(config.RELAY_2_PIN, GPIO.OUT)

# OFF initially
GPIO.output(config.RELAY_1_PIN, GPIO.LOW)
GPIO.output(config.RELAY_2_PIN, GPIO.LOW)

# ---------------- LOAD MODEL ----------------
model = YOLO("best.pt")

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(config.CAMERA_INDEX)

if not cap.isOpened():
    print("❌ Camera not detected")
    exit()

print("✅ System Started")

last_detection_time = 0
DELAY_OFF = 5  # seconds before turning OFF relay

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO
    results = model(frame)

    person_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Class 0 = person (for YOLO models)
            if cls == 0 and conf > config.CONFIDENCE_THRESHOLD:
                person_detected = True

    # ---------------- RELAY LOGIC ----------------
    if person_detected:
        print("👤 Person Detected → RELAY ON")
        GPIO.output(config.RELAY_1_PIN, GPIO.HIGH)
        GPIO.output(config.RELAY_2_PIN, GPIO.HIGH)
        last_detection_time = time.time()
    else:
        # Turn OFF after delay
        if time.time() - last_detection_time > DELAY_OFF:
            print("🚫 No Person → RELAY OFF")
            GPIO.output(config.RELAY_1_PIN, GPIO.LOW)
            GPIO.output(config.RELAY_2_PIN, GPIO.LOW)

    # ---------------- DISPLAY ----------------
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()
GPIO.cleanup()
