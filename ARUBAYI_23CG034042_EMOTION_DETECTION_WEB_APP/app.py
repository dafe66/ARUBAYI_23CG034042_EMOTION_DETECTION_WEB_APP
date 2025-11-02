from flask import Flask, render_template, request, jsonify
from deepface import DeepFace
import base64
import cv2
import numpy as np
import os

app = Flask(__name__, static_folder='static', template_folder='templates')

@app.route('/')
def index():
    return render_template('index.html')  # ✅ Make sure your HTML is named index.html

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'Empty filename'})

    try:
        path = os.path.join('uploads', file.filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(path)

        result = DeepFace.analyze(img_path=path, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']
        confidence = list(result[0]['emotion'].values())[0]
        all_emotions = {k: round(v, 2) for k, v in result[0]['emotion'].items()}

        return jsonify({
            'success': True,
            'message': f'Emotion detected successfully for {file.filename}',
            'emotion': dominant_emotion,
            'confidence': confidence / 100,
            'all_emotions': all_emotions
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/process_live_image', methods=['POST'])
def process_live_image():
    try:
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        npimg = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        result = DeepFace.analyze(img_path=img, actions=['emotion'], enforce_detection=False)
        dominant_emotion = result[0]['dominant_emotion']
        confidence = list(result[0]['emotion'].values())[0]
        all_emotions = {k: round(v, 2) for k, v in result[0]['emotion'].items()}

        return jsonify({
            'success': True,
            'message': 'Live image processed successfully!',
            'emotion': dominant_emotion,
            'confidence': confidence / 100,
            'all_emotions': all_emotions
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
