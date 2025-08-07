from flask import Flask, render_template, request, jsonify, url_for
import os
from keras.models import load_model
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import re
from datetime import datetime
from groq import Groq

app = Flask(__name__)

# Configure Upload Folder
UPLOAD_FOLDER = os.path.join('static', 'user_images')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max-limit

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Groq API Configuration
GROQ_API_KEY = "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"
groq_client = Groq(api_key=GROQ_API_KEY)

# Global variables
ims = 260
num_classes = 4
labels = {0: 'glioma_tumor', 1: 'meningioma_tumor', 2: 'no_tumor', 3: 'pituitary_tumor'}

# Load Detection Model
try:
    detection_model = load_model(os.path.join('models', 'Detector.h5'), compile=False)
    detection_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print("Detection model loaded successfully.")
except Exception as e:
    print(f"Error loading detection model: {e}")
    detection_model = None

# Load Classification Model
def create_classification_model():
    base_model = keras.applications.EfficientNetB2(
        weights="imagenet",
        input_shape=(ims, ims, 3),
        include_top=False,
    )
    x = inputs = keras.Input(shape=(ims, ims, 3))
    x = base_model(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.5)(x)
    outputs = keras.layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs)

try:
    classification_model = create_classification_model()
    classification_model.load_weights('./models/Classifier.h5')
    classification_model.build(keras.layers.InputLayer(input_shape=(ims, ims, 3)))
    print("Classification model loaded successfully.")
except Exception as e:
    print(f"Error loading classification model: {e}")
    classification_model = None

def preprocess_for_detection(image):
    img = image.resize((224, 224))
    img = img.convert('RGB')
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

def preprocess_for_classification(image):
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize((ims, ims))
    image_array = keras.preprocessing.image.img_to_array(image)
    return np.expand_dims(image_array, axis=0)

def get_ai_explanation(tumor_type):
    prompt = f"""
    Create a detailed explanation about {tumor_type} with proper HTML formatting.
    Include these sections with emojis:

    Structure the response exactly like this:
    <div class="english-section">
        <h4>🧠 About {tumor_type}</h4>
        <p>[Detailed explanation]</p>
        
        <h4>🔍 Common Symptoms</h4>
        <ul>
            <li>[Symptom 1]</li>
            <li>[Symptom 2]</li>
            <li>[Symptom 3]</li>
        </ul>
        
        <h4>⚕️ Diagnosis Methods</h4>
        <p>[Diagnosis details]</p>
        
        <h4>💊 Treatment Options</h4>
        <p>[Treatment details]</p>
        
        <h4>🏥 When to Consult</h4>
        <p>[Consultation advice]</p>
    </div>

    <div class="hindi-section">
        <h4>🧠 {tumor_type} के बारे में</h4>
        <p>[Hindi explanation]</p>
        
        <h4>🔍 सामान्य लक्षण</h4>
        <ul>
            <li>[Hindi symptom 1]</li>
            <li>[Hindi symptom 2]</li>
            <li>[Hindi symptom 3]</li>
        </ul>
        
        <h4>⚕️ निदान विधियां</h4>
        <p>[Hindi diagnosis details]</p>
        
        <h4>💊 उपचार विकल्प</h4>
        <p>[Hindi treatment details]</p>
        
        <h4>🏥 डॉक्टर से कब मिलें</h4>
        <p>[Hindi consultation advice]</p>
    </div>
    """
    
    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=2048,
            top_p=1,
            stream=False
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error generating explanation: {str(e)}"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/detection", methods=['GET', 'POST'])
def detection():
    if request.method == 'POST':
        if detection_model is None:
            return render_template('detection.html', error="Detection model not loaded properly.")
        
        try:
            image = request.files.get('image')
            name = request.form.get('name')

            if not image or not name:
                return render_template('detection.html', error="Please provide both image and name.")

            name = re.sub(r'[^\w\-_. ]', '_', name)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{name}_{timestamp}.jpg"
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            image.save(path)

            img = Image.open(path)
            detection_input = preprocess_for_detection(img)
            detection_result = detection_model.predict(detection_input).squeeze()
            
            has_tumor = detection_result > 0.5
            detection_text = "TUMOR DETECTED" if has_tumor else "NO TUMOR DETECTED"

            return render_template('detection.html',
                                prediction=detection_text,
                                image_url=url_for('static', filename=f'user_images/{filename}'),
                                has_tumor=has_tumor)

        except Exception as e:
            return render_template('detection.html', error=f"Error during detection: {str(e)}")

    return render_template('detection.html')

@app.route("/classification", methods=['GET', 'POST'])
def classification():
    return render_template('classification.html')

@app.route("/classify", methods=['POST'])
def classify():
    if classification_model is None:
        return jsonify({'error': 'Classification model not loaded properly'})

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"classification_{timestamp}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        image = Image.open(filepath)
        processed_image = preprocess_for_classification(image)
        
        predictions = classification_model.predict(processed_image).flatten()
        confidences = {labels[i]: float(predictions[i]) for i in range(num_classes)}
        sorted_predictions = dict(sorted(confidences.items(), key=lambda x: x[1], reverse=True))
        
        # Get AI explanation for the top prediction
        top_tumor_type = list(sorted_predictions.keys())[0]
        explanation = get_ai_explanation(top_tumor_type)
        
        response = {
            'predictions': sorted_predictions,
            'explanation': explanation,
            'image_url': url_for('static', filename=f'user_images/{filename}')
        }
        
        return jsonify(response)
    
    except Exception as e:
        if 'filepath' in locals() and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Error during classification: {str(e)}'})

@app.route("/get_explanation/<tumor_type>")
def get_explanation(tumor_type):
    try:
        explanation = get_ai_explanation(tumor_type)
        return jsonify({'explanation': explanation})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True)