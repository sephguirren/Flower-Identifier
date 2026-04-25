import os
import random
from flask import Flask, request, render_template, redirect
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB max upload size
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the modern .keras model
model = tf.keras.models.load_model('flower_model.keras')

# Updated Dictionary with multiple descriptions for dynamic rendering
FLOWER_INFO = {
    0: {
        "name": "Daisy", 
        "type": "Perennial", 
        "descriptions": [
            "A classic flower with a bright yellow center and white petals, often symbolizing innocence and purity.",
            "Daisies are incredibly resilient and can be found blooming on every continent except Antarctica.",
            "These cheerful blooms uniquely open their petals to the sun at dawn and close them again at dusk."
        ]
    },
    1: {
        "name": "Dandelion", 
        "type": "Perennial Herb", 
        "descriptions": [
            "Recognizable by their delicate, fluffy white spherical seed heads, which develop after the initial blooming phase.",
            "Each white parachute on the seed head can carry a single seed for miles on the wind to propagate new growth.",
            "Often viewed as a symbol of hope and wishes, these white puffballs are a crucial late-stage part of the plant's life cycle."
        ]
    },
    2: {
        "name": "Rose", 
        "type": "Perennial Shrub", 
        "descriptions": [
            "Known for their beauty and fragrance, roses have been cultivated for centuries across the globe.",
            "With woody stems that are often armed with sharp prickles, they are a classic symbol of romance and passion.",
            "The intricate, multi-layered petals of this flower make it one of the most structurally complex garden blooms."
        ]
    },
    3: {
        "name": "Sunflower", 
        "type": "Annual", 
        "descriptions": [
            "Tall plants famous for their large yellow flower heads that track the movement of the sun.",
            "The center of this flower is actually made up of thousands of tiny individual blooms that mature into seeds.",
            "A striking botanical giant that is historically cultivated for its edible oils and highly nutritious seeds."
        ]
    },
    4: {
        "name": "Tulip", 
        "type": "Perennial Bulb", 
        "descriptions": [
            "Spring-blooming perennials that grow from bulbs, known for their vibrant, cup-shaped flowers.",
            "Historically so highly prized that they once caused 'Tulip Mania,' a massive economic bubble in the 17th century.",
            "These flowers are practically perfectly symmetrical, possessing three petals and three sepals that look nearly identical."
        ]
    }
}

def predict_flower(image_path):
    # MobileNetV2 expects 224x224 images
    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Preprocessing is handled automatically inside our .keras model
    
    # Make prediction
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)
    
    return predicted_class_index, confidence

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Get prediction and confidence score
            class_index, confidence = predict_flower(filepath)
            
            # Fetch the base data, or fallback if unknown
            base_data = FLOWER_INFO.get(class_index, {
                "name": "Unknown", 
                "type": "N/A", 
                "descriptions": ["Flower not recognized. Please try a clearer image."]
            })
            
            # Select a random description from the list
            selected_description = random.choice(base_data["descriptions"])
            
            # Package it perfectly for our existing HTML template
            flower_data = {
                "name": base_data["name"],
                "type": base_data["type"],
                "description": selected_description
            }
            
            # Convert confidence to a percentage for the UI
            confidence_pct = round(confidence * 100, 2)
            
            return render_template('result.html', flower=flower_data, image_filename=filename, confidence=confidence_pct)
            
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)