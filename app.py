from flask import Flask, request, jsonify
from PIL import Image
import io
import logging
logging.basicConfig(level=logging.INFO)

# Import your prediction function
from src.services.ocr_service import predict_single_image_by_crnn_model  

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    logging.info("Received a request")
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert('L') 
    except Exception as e:
        return jsonify({"error": f"Invalid image: {str(e)}"}), 400

    try:
        prediction = predict_single_image_by_crnn_model("./src/constants/vocab.json", "./src/models/trained/crnn_epoch_200.pth",img)
        return jsonify({"prediction": prediction}), 200
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=5050)