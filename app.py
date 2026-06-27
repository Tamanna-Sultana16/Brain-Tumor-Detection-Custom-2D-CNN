from flask import Flask, render_template, request, redirect, url_for
import os

# Reduce TensorFlow/absl verbosity and disable oneDNN optimizations to avoid startup messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["ABSL_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import cv2
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn-parameters-improvement-05-0.97.keras")
IMG_WIDTH, IMG_HEIGHT = (128, 128)

app = Flask(__name__)

# Load model once at startup
model = load_model(MODEL_PATH)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def crop_brain_contour(image):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if len(cnts) == 2 else cnts[1]
        if not cnts:
            return image

        c = max(cnts, key=cv2.contourArea)
        extLeft = tuple(c[c[:, :, 0].argmin()][0])
        extRight = tuple(c[c[:, :, 0].argmax()][0])
        extTop = tuple(c[c[:, :, 1].argmin()][0])
        extBot = tuple(c[c[:, :, 1].argmax()][0])

        new_image = image[extTop[1] : extBot[1], extLeft[0] : extRight[0]]
        if new_image.size == 0:
            return image

        return new_image
    except Exception:
        return image


def preprocess_image_from_bytes(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")

    image = crop_brain_contour(image)
    image = cv2.resize(image, dsize=(IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return image


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return render_template("index.html", error="Please upload a PNG/JPG image file.")

    try:
        file_bytes = file.read()
        img = preprocess_image_from_bytes(file_bytes)
        x = np.expand_dims(img, axis=0)

        preds = model.predict(x)
        # model was trained with binary labels; assume sigmoid output or one unit
        score = float(preds.flatten()[0])
        label = "Tumor detected" if score >= 0.5 else "No tumor detected"

        return render_template("result.html", label=label, score=round(score, 4))
    except Exception as e:
        return render_template("index.html", error=f"Error processing image: {e}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
