import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import matplotlib
matplotlib.use('Agg')

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image

import torch
import torch.nn as nn

from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

model_detect = YOLO('yolov8n.pt')
print(f"Detection model loaded on device: {model_detect.device}")

model_segment = YOLO('yolov8n-seg.pt')
print(f"Segmentation model loaded on device: {model_segment.device}")

os.makedirs('uploads', exist_ok=True)
os.makedirs('detections', exist_ok=True)


@app.route('/health', methods=['GET'])
def health():
    return {
        'status': 'healthy',
        'app': 'What YOLO Sees',
        'models': {
            'detection': 'yolov8n.pt',
            'segmentation': 'yolov8n-seg.pt'
        }
    }


@app.route('/detect', methods=['POST'])
def detect():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400

        file = request.files['image']

        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        mode = request.form.get('mode', 'bbox')

        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({'error': 'Invalid image file'}), 400

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        model = model_segment if mode == 'segment' else model_detect

        results = model(image_rgb, device='cpu', verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            masks = result.masks if hasattr(result, 'masks') and result.masks is not None else None

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = float(box.conf[0])

                if masks is not None and mode == 'segment':
                    mask = masks.data[i].cpu().numpy()
                    mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                    mask_cropped = mask_resized[y1:y2, x1:x2]
                    img_cropped = image[y1:y2, x1:x2]
                    img_rgba = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2BGRA)
                    mask_binary = (mask_cropped > 0.5).astype(np.uint8) * 255
                    img_rgba[:, :, 3] = mask_binary
                    _, buffer = cv2.imencode('.png', img_rgba, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                    cropped_base64 = base64.b64encode(buffer).decode('utf-8')
                    image_format = 'png'
                else:
                    cropped_image = image[y1:y2, x1:x2]
                    _, buffer = cv2.imencode('.jpg', cropped_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cropped_base64 = base64.b64encode(buffer).decode('utf-8')
                    image_format = 'jpeg'

                detections.append({
                    'class_name': class_name,
                    'confidence': round(confidence * 100, 2),
                    'bbox': {
                        'x1': int(x1),
                        'y1': int(y1),
                        'x2': int(x2),
                        'y2': int(y2)
                    },
                    'cropped_image': f'data:image/{image_format};base64,{cropped_base64}'
                })

        annotated_image_rgb = results[0].plot()
        annotated_image_bgr = cv2.cvtColor(annotated_image_rgb, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', annotated_image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        annotated_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'detections': detections,
            'total_detections': len(detections),
            'annotated_image': f'data:image/jpeg;base64,{annotated_base64}'
        })

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"ERROR in /detect endpoint:")
        print(error_details)
        return jsonify({
            'error': str(e),
            'details': error_details
        }), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("What YOLO Sees - AI Object Detection")
    print("="*50)
    print(f"Detection model: {len(model_detect.names)} classes")
    print(f"Segmentation model: {len(model_segment.names)} classes")
    print(f"\nServer running at: http://localhost:8081")
    print(f"Open web.html in your browser to get started!")
    print("="*50 + "\n")
    app.run(host='localhost', port=8081, debug=False, threaded=True, use_reloader=False)