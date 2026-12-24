# YOLO object detection and instance segmentation

Upload an image to compare bounding boxes and segmentation masks. A Flask API runs pretrained YOLOv8n models on the CPU and returns an annotated image and confidence scores.

## Run locally

From the repository root, activate a fresh Python 3.11 virtual environment and run:

```sh
python -m pip install -r requirements.txt
python app.py
```

Check [server health](http://localhost:8081/health). Keep the development server local.

## Try it

Open `web.html` and choose an image. Compare the two modes on the same photo. The `POST /detect` endpoint accepts multipart fields `image` and `mode` (`bbox` or `segment`). First launch needs internet access for the official Ultralytics `yolov8n.pt` and `yolov8n-seg.pt` files unless already present. Use trusted model files only.
