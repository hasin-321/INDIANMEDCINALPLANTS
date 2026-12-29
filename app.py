from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import base64
import io
from PIL import Image

# Initialize Flask app
app = Flask(__name__)

# Load the trained CNN model
model = tf.keras.models.load_model('plant_image_classification_model_final.keras')

# Define class labels (replace with actual class names)
class_names = [
 'Aloevera', 
 'Amla', 
 'Amruta_Balli', 
 'Arali', 'Ashoka', 
 'Ashwagandha', 
 'Avacado', 
 'Bamboo', 
 'Basale', 
 'Betel', 
 'Betel_Nut', 
 'Brahmi', 
 'Castor', 
 'Curry_Leaf', 
 'Doddapatre', 
 'Ekka', 
 'Ganike', 
 'Gauva', 
 'Geranium', 
 'Henna', 
 'Hibiscus', 
 'Honge', 
 'Insulin', 
 'Jasmine', 
 'Lemon', 
 'Lemon_grass', 
 'Mango', 
 'Mint', 
 'Nagadali', 
 'Neem', 
 'Nithyapushpa', 
 'Nooni', 
 'Pappaya', 
 'Pepper', 
 'Pomegranate', 
 'Raktachandini', 
 'Rose', 
 'Sapota', 
 'Tulasi',
 'Wood_sorel'
]  # Update this list

# Ensure Flask knows where to find templates and static files
app.template_folder = "templates"
app.static_folder = "static"

# Home route
@app.route("/")
def home():
    return render_template("index.html")  # Make sure "index.html" is in "templates" folder

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        image_data = data["image"]
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image = image.resize((150, 150))  # Resize to model input size
        image = np.array(image) / 255.0  # Normalize
        image = np.expand_dims(image, axis=0)  # Add batch dimension

        # Make prediction
        predictions = model.predict(image)
        predicted_class = np.argmax(predictions)
        confidence = predictions[0][predicted_class]

        return jsonify({
            "class_name": class_names[predicted_class],
            "confidence": float(confidence)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True, port=5000)
