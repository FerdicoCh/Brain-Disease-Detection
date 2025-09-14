import os
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Function for loading and processing data
def load_data(image_size=(64, 64), extracted_folder='brain_dataset'):
    ct_brain_data = pd.read_csv(os.path.join(extracted_folder, 'ct_brain.csv'))
    data = []
    labels = []

    for _, row in ct_brain_data.iterrows():
        jpg_path = os.path.join(extracted_folder, 'files', row['jpg'].lstrip('/')) if 'jpg' in row else None
        dcm_path = os.path.join(extracted_folder, 'files', row['dcm'].lstrip('/')) if 'dcm' in row else None
        img_path = jpg_path if jpg_path and os.path.exists(jpg_path) else dcm_path
        label = row['type']
        try:
            if img_path and os.path.exists(img_path):
                if img_path.lower().endswith('.dcm'):
                    dicom_data = pydicom.dcmread(img_path)
                    img_array = apply_voi_lut(dicom_data.pixel_array, dicom_data)
                    if dicom_data.PhotometricInterpretation == "MONOCHROME1":
                        img_array = np.amax(img_array) - img_array
                else:
                    img = Image.open(img_path).convert("L")
                    img = img.resize(image_size)
                    img_array = np.array(img)
                data.append(img_array.flatten() / 255.0)  # Normalize pixel values
                labels.append(label)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    return np.array(data), np.array(labels)


# Function to encode labels
def encode_labels(labels):
    label_encoder = LabelEncoder()
    return label_encoder.fit_transform(labels), label_encoder


# Function to train and evaluate the model
def train_and_evaluate_model(X_train, X_test, y_train, y_test, model_type='SVM'):
    if model_type == 'Random Forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == 'SVM':
        model = SVC(kernel='linear', C=1, random_state=42)
    else:
        raise ValueError("Model type must be 'Random Forest' or 'SVM'")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{model_type} Accuracy: {accuracy:.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    return model, accuracy, y_pred


# Function to get the best model based on accuracy
def get_best_model(X_train, X_test, y_train, y_test):
    rf_model, rf_accuracy, _ = train_and_evaluate_model(X_train, X_test, y_train, y_test, model_type='Random Forest')
    svm_model, svm_accuracy, _ = train_and_evaluate_model(X_train, X_test, y_train, y_test, model_type='SVM')

    best_model = rf_model if rf_accuracy > svm_accuracy else svm_model
    return best_model


# Function to predict with the model
def predict(model, X):
    return model.predict(X)


# Saving the best model to the root directory as "svm_model.pkl"
def save_model(model, filename="svm_model.pkl"):
    with open(filename, 'wb') as f:
        pickle.dump(model, f)


# Loading a previously saved model
def load_model(filename="svm_model.pkl"):
    with open(filename, 'rb') as f:
        return pickle.load(f)


# Step 1: Load and preprocess the data
extracted_folder = 'brain_dataset'
image_size = (64, 64)
data, labels = load_data(image_size, extracted_folder)

# Step 2: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# Step 3: Encode the labels
y_train_encoded, label_encoder = encode_labels(y_train)
y_test_encoded, _ = encode_labels(y_test)

# Step 4: Train the best model
best_model = get_best_model(X_train, X_test, y_train_encoded, y_test_encoded)

# Step 5: Save the model to disk
save_model(best_model, "svm_model.pkl")
print("Model saved successfully!")


