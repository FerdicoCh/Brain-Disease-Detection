from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import pickle
import pydicom
import cv2  # OpenCV for image resizing
import os
from model import load_data, encode_labels

app = Flask(__name__)

# Load the SVM model from the file
svm_model = pickle.load(open("svm_model.pkl", "rb"))

# Load data and preprocess
extracted_folder = 'brain_dataset'
image_size = (64, 64)
data, labels = load_data(image_size, extracted_folder)

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# Encode labels
from sklearn.preprocessing import LabelEncoder
y_train_encoded, label_encoder = encode_labels(y_train)
y_test_encoded, _ = encode_labels(y_test)

# Route for the home page
@app.route('/')
def home():
    return render_template('index2copy.html')

# Route for handling image upload and prediction
@app.route('/predict', methods=['POST'])
def predict_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    try:
        # Check file extension to decide how to process the file
        file_extension = file.filename.split('.')[-1].lower()

        if file_extension in ['jpg', 'jpeg', 'png', 'bmp', 'gif']:
            # Handle common image formats using PIL
            img = Image.open(file)
            img = img.convert('L').resize(image_size)  # Convert to grayscale and resize
            img_array = np.array(img).flatten() / 255.0  # Normalize
        elif file_extension == 'dcm':
            # Handle .dcm (DICOM) file using pydicom
            dicom_data = pydicom.dcmread(file)
            img_array = dicom_data.pixel_array

            # Ensure the image data is 2D (some DICOM files may contain multiple frames)
            if len(img_array.shape) > 2:
                img_array = img_array[:, :, 0]  # Take the first channel/frame

            # Normalize pixel values to range [0, 255] and convert to uint8
            img_array = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            # Resize the image using OpenCV
            img_array = cv2.resize(img_array, image_size, interpolation=cv2.INTER_AREA)

            # Flatten and normalize
            img_array = img_array.flatten() / 255.0
        else:
            return jsonify({'error': 'Unsupported file format'})

        # Make prediction using the SVM model
        prediction = svm_model.predict(np.expand_dims(img_array, axis=0))

        # Decode the label
        label = label_encoder.inverse_transform(prediction)
        result = label[0]

        return jsonify({'prediction': result})

    except Exception as e:
        return jsonify({'error': f"An error occurred while processing the file: {e}"})

if __name__ == '__main__':
    app.run(debug=True)
