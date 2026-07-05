import os
import joblib
import base64
import io
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from PIL import Image

# Initialize the Flask application
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-only-insecure-key')

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


def allowed_file(filename: str) -> bool:
    """
    Check if the file has one of the allowed extensions.
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Load the trained model using joblib
model_path = os.path.join('model', 'rf_preprocessed.pkl')
try:
    model = joblib.load(model_path)
    print("✅ Model loaded successfully!")
except Exception as e:
    print("❌ Error loading model:", e)
    model = None


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Preprocess the image:
    - Opens the image
    - Resizes it to 224x224 pixels
    - Converts it to RGB
    - Normalizes the pixel values to the range 0-1
    - Flattens it to match the expected input format for the classifier
    """
    try:
        with Image.open(image_path) as image:
            image = image.resize((224, 224)).convert('RGB')
            image_array = np.array(image) / 255.0
            processed_image = image_array.flatten().reshape(1, -1)
            print(f"✅ Processed image shape: {processed_image.shape}")
            return processed_image
    except Exception as e:
        print("❌ Error processing image:", e)
        return None


def encode_image_to_base64(image_path: str) -> str:
    """
    Encode the image file as a Base64 string for embedding in HTML.
    """
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
            # Determine MIME type based on file extension
            ext = os.path.splitext(image_path)[1].lower().replace('.', '')
            if ext == 'jpg':
                ext = 'jpeg'
            return f"data:image/{ext};base64,{encoded_string}"
    except Exception as e:
        print("❌ Error encoding image to Base64:", e)
        return None


@app.route('/')
def index():
    
    return render_template('mainpage.html')


@app.route('/predict', methods=['POST'])
def predict():
    
    if 'file' not in request.files:
        flash('❌ No file part in the request.')
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        flash('❌ No file selected.')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        # Save the uploaded file securely
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        print(f"📂 File saved at: {file_path}")

        # Preprocess the image for prediction
        processed_image = preprocess_image(file_path)
        if processed_image is None:
            flash('❌ Error processing image.')
            os.remove(file_path)
            return redirect(url_for('index'))

        # Ensure the model is loaded
        if model is None:
            flash('❌ Model is not loaded properly.')
            os.remove(file_path)
            return redirect(url_for('index'))

        # Generate prediction from the model
        try:
            prediction = model.predict(processed_image)
            print(f"🔍 Raw Prediction Output: {prediction}")
        except Exception as e:
            flash(f'❌ Prediction error: {str(e)}')
            os.remove(file_path)
            return redirect(url_for('index'))

        # Map the numeric prediction to class labels
        class_mapping = {0: 'Apple_Ripe', 1: 'Apple_Rot', 2: 'Apple_Partially_Ripe'}
        predicted_class = class_mapping.get(prediction[0], "Unknown")
        print(f"✅ Final Predicted Class: {predicted_class}")

        # Encode the uploaded image to Base64 for displaying on the page
        encoded_image = encode_image_to_base64(file_path)

        # Clean up by removing the uploaded file from the server
        os.remove(file_path)

        # Render the template with both the prediction and the image
        return render_template('mainpage.html', prediction=predicted_class, uploaded_image=encoded_image)

    flash('❌ Allowed file types are png, jpg, jpeg, gif.')
    return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(debug=True)
