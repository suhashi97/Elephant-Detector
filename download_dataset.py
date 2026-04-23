from roboflow import Roboflow

rf = Roboflow(api_key="zasmevQnFLBEAjlD2snZ")
project = rf.workspace("ilakiyaa").project("elephant-detection-h9pf7")
version = project.version(2)
dataset = version.download("yolov8")

print("✅ Dataset 4 downloaded!")
print("📁 Location:", dataset.location)