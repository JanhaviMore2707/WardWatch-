# Run in Google Colab (Runtime > Change runtime type > T4 GPU)
# 1) !pip install ultralytics roboflow
# 2) Download a pothole dataset in YOLOv8 format, e.g. from Roboflow Universe
#    (search "pothole detection", click Download > YOLOv8) or Kaggle.
#    Make sure you are allowed to use it, and cite it in your report.
from ultralytics import YOLO

model = YOLO("yolov8n.pt")                    # small, fast pretrained model
model.train(data="/content/dataset/data.yaml", # path to your dataset's data.yaml
            epochs=50, imgsz=640, batch=16)
metrics = model.val()                          # prints precision, recall, mAP -> put in report
print("Precision:", metrics.box.mp, "Recall:", metrics.box.mr, "mAP50:", metrics.box.map50)
# Best weights are saved at runs/detect/train/weights/best.pt
# Download best.pt and copy it to wardwatch/model/best.pt
