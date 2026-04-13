# Moodle OCR Service

A high-performance OCR (Optical Character Recognition) service built with **PyTorch** and **Flask**. This service utilizes a **CRNN (Convolutional Recurrent Neural Network)** architecture to recognize text from images, specifically optimized for sequence-based character recognition.

## 🚀 Features

- **CRNN Architecture**: Combines CNN for feature extraction and Bidirectional LSTM for sequence modeling.
- **Connectionist Temporal Classification (CTC)**: Uses CTC loss/decoding for handling variable-length text sequences without per-character alignment.
- **RESTful API**: Simple Flask-based endpoint for image prediction.
- **Dockerized**: Easy deployment using Docker containers.
- **English-Ready**: Clean codebase with English documentation and comments.

## 🏗️ Architecture

The model follows the classic CRNN structure:
1.  **Convolutional Layers**: Extracts a feature sequence from the input image.
2.  **Recurrent Layers (Bi-LSTM)**: Predicts a label distribution for each frame in the feature sequence.
3.  **Transcription Layer (CTC)**: Translates the per-frame predictions into the final label sequence by removing duplicates and blanks.

```mermaid
graph TD
    A[Input Image] --> B[CNN Backbone]
    B --> C[Feature Maps]
    C --> D[Bidirectional LSTM]
    D --> E[Transcription Layer - CTC]
    E --> F[Predicted Text]
```

## 📂 Project Structure

```text
.
├── app.py              # Flask API entry point
├── Dockerfile          # Containerization configuration
├── requirements.txt    # Python dependencies
├── src/
│   ├── constants/      # Vocabulary and configuration files
│   ├── models/         # CRNN model architecture (CRNN.py)
│   ├── services/       # OCR prediction logic (ocr_service.py)
│   └── utils/          # Model loading and Label Encoding utilities
└── resources/          # Model weights and assets (if any)
```

## 🛠️ Installation

### Local Setup

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd ocr-service
    ```

2.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the service**:
    ```bash
    python app.py
    ```
    The service will start on `http://localhost:5050`.

### Docker Setup

1.  **Build the image**:
    ```bash
    docker build -t ocr-service .
    ```

2.  **Run the container**:
    ```bash
    docker run -p 5050:5050 ocr-service
    ```
    *Note: Ensure the internal port in `app.py` (5050) matches your mapping.*

## 📡 API Documentation

### Predict Text from Image

**Endpoint**: `POST /predict`

**Request Body**: `multipart/form-data`
- `image`: The image file to process (PNG, JPG, JPEG).

**Example using `curl`**:
```bash
curl -X POST -F "image=@/path/to/your/image.png" http://localhost:5050/predict
```

**Success Response**:
```json
{
  "prediction": "Extracted Text Content"
}
```

**Error Response**:
```json
{
  "error": "Detailed error message"
}
```

## 🧠 Model Information

- **Input Size**: Standardized to `32px` height.
- **Model Path**: Weights are expected at `./src/models/trained/crnn_epoch_200.pth`.
- **Vocabulary**: Defined in `./src/constants/vocab.json`.

## 👤 Credits & License

Developed by Braden Nguyen.
For inquiries, please contact: bradennguyen.dev@gmail.com
