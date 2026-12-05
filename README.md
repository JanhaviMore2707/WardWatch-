# WardWatch v2

## Run
    py -m pip install -r requirements.txt
    py app.py            # open http://127.0.0.1:5000

## Demo data for the staff dashboard
    py seed.py           # adds SAMPLE reports (labelled "Sample data")
    py seed.py --clear   # removes them

## Pages
- `/`            citizen: photo + map pin + language -> detection -> review
- `/track`       track a complaint by ID (WW-0001)
- `/staff`       ward staff: map, charts, status updates, CSV export (login page, password ward123, or set STAFF_PASS)

- `/video`       scan a road video (about 2 frames per second), shows the best frames
- Auto-email and online deployment: see DEPLOY.md

## Detection
If Windows blocks PyTorch (Smart App Control), export the model to ONNX in Colab and put `best.onnx` in `model/`;
the app then detects with OpenCV only.
Train YOLOv8n (see train_yolo.py) and save weights as `model/best.pt`.
