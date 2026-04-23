from ultralytics import YOLO

model = YOLO('yolov8n.pt')

print("Starting OPTIMIZED training...")

results = model.train(
    data='elephant-merged/data.yaml',
    epochs=50,        # Reduced from 100 to 50
    imgsz=416,        # Reduced from 640 to 416 (3x faster!)
    batch=16,         # Increased from 8 to 16 (faster processing)
    patience=15,
    name='elephant_detector',
    device='cpu',
    workers=4,        # Use more CPU cores
    cache=True,       # Cache images in RAM (much faster!)
    verbose=True
)

print("Training complete!")
print("Model saved at: runs/detect/elephant_detector/weights/best.pt")