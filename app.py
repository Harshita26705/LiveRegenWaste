from flask import Flask, render_template, Response, request
import cv2
import cvzone
import h5py
from cvzone.ClassificationModule import Classifier
import os
import numpy as np

app = Flask(__name__)

# Load model
with h5py.File('classifier/Resources/Model/keras_model.h5', 'r+') as f:
    model_config = f.attrs['model_config']
    model_config = model_config.replace('"groups": 1,', '')
    f.attrs['model_config'] = model_config

classifier = Classifier('classifier/Resources/Model/keras_model.h5',
                        'classifier/Resources/Model/labels.txt')

# Load assets
imgArrow = cv2.imread('classifier/Resources/arrow.png', cv2.IMREAD_UNCHANGED)
blank_image = np.zeros((720, 1280, 4), dtype=np.uint8)
blank_image[:, :, 3] = 255

# Load waste images
imgWasteList = []
for path in os.listdir('classifier/Resources/Waste'):
    img = cv2.imread(os.path.join('classifier/Resources/Waste', path), cv2.IMREAD_UNCHANGED)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    imgWasteList.append(img)

# Load bin images
imgBinsList = []
for path in os.listdir('classifier/Resources/Bins'):
    img = cv2.imread(os.path.join('classifier/Resources/Bins', path), cv2.IMREAD_UNCHANGED)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    imgBinsList.append(img)

classDic = {0: None, 1: 4, 2: 4, 3: 4, 4: 2, 5: 3, 6: 1, 7: 3, 8: 2, 9: 1}
bin_names = {1: "Recyclable", 2: "Hazardous", 3: "Food", 4: "Residual"}

def generate_frames(cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"Camera {cam_index} not available, switching to camera 0")
        cap = cv2.VideoCapture(0)

    while True:
        success, img = cap.read()
        if not success:
            continue

        imgResize = cv2.resize(img, (454, 340))
        imgBackground = cv2.imread('classifier/Resources/background.png')

        prediction = classifier.getPrediction(img)
        classID = prediction[1]

        waste_image = blank_image.copy()
        if 0 <= classID - 1 < len(imgWasteList):
            waste_image = imgWasteList[classID - 1]
            imgBackground = cvzone.overlayPNG(imgBackground, imgArrow, (978, 320))
            binID = classDic[classID]
            if binID is not None:
                imgBackground = cvzone.overlayPNG(imgBackground, imgBinsList[binID - 1], (895, 374))
                # No text displayed

        imgBackground[148:148 + 340, 159:159 + 454] = imgResize

        ret, buffer = cv2.imencode('.jpg', imgBackground)
        frame = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    cam_index = int(request.args.get('cam', 0))
    return Response(generate_frames(cam_index),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)

