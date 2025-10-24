from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load SavedModel
saved_model_path = os.path.join(os.path.dirname(__file__), "final_densenet121_savedmodel")
model = tf.saved_model.load(saved_model_path)
infer = model.signatures["serving_default"]  # get inference function

# Class names (update according to your dataset)
class_names = ["BAC_PNEUMONIA", "NORMAL", "VIR_PNEUMONIA"]

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", prediction="No file uploaded")

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", prediction="No file selected")

        # Save uploaded file in static folder
        filename = file.filename
        filepath = os.path.join("static", filename)
        file.save(filepath)

        # Preprocess image
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Run inference
        preds = infer(tf.constant(img_array))
        output_key = list(preds.keys())[0]   # get first key
        probs = preds[output_key].numpy()
        pred_class = class_names[np.argmax(probs)]

        return render_template("index.html",
                               prediction=f"Prediction: {pred_class}",
                               img_filename=filename)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
