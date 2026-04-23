from ultralytics import YOLO
import cv2, time
 
MODEL_PATH = 'elephant_best.pt'
CONFIDENCE = 0.75   # raised from 0.70 for stricter detection
CAMERA = 0
 
print("Loading elephant detector...")
model = YOLO(MODEL_PATH)
print("Model loaded! Opening camera...")
 
cap = cv2.VideoCapture(CAMERA)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
 
if not cap.isOpened():
    print("ERROR: Cannot open camera!")
    exit()
 
print("Camera running! Press Q to quit.")
 
while True:
    ret, frame = cap.read()
    if not ret:
        break
 
    start = time.time()
    results = model(frame, conf=CONFIDENCE, verbose=False)
 
    elephant_found = False
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 80), 3)
        label = f"ELEPHANT {conf:.0%}"
        cv2.putText(frame, label, (x1 + 5, y1 - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 80), 2)
        elephant_found = True
 
    if elephant_found:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (0, 0, 200), -1)
        cv2.putText(frame, "ELEPHANT DETECTED!",   # removed emoji - OpenCV cant render it
                    (20, 38), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
 
    fps = 1.0 / (time.time() - start + 0.001)   # +0.001 prevents divide-by-zero (fixes ????)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
 
    cv2.imshow("Elephant Detector - Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
 
cap.release()
cv2.destroyAllWindows()
print("Detector stopped.")
 