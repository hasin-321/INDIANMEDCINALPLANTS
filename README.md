# Indian Medicinal Plants Identifier

A Flask web application that identifies 40 species of Indian medicinal plants from uploaded images using a TensorFlow/Keras CNN model.

## Architecture

```mermaid
flowchart LR
    subgraph Training ["Training (model/model.py)"]
        DATA["Plant Image Dataset<br/>(150×150 RGB + Augmentation)"] --> CNN_T["Keras CNN<br/>(3× Conv2D+MaxPool → Dense 128 → Softmax 40)"]
        CNN_T --> MODEL["plant_image_classification_model_final.keras<br/>(Git LFS)"]
    end

    subgraph Inference ["Web App (app.py + templates/index.html)"]
        USER["User Browser<br/>(Upload Image)"] -->|"Base64 POST /predict"| FLASK["Flask Backend<br/>(Pillow resize 150×150, normalize /255)"]
        MODEL --> FLASK
        FLASK -->|"JSON: class_name, confidence"| USER
    end
```

## Project Structure

- `app.py` — Flask backend serving the web UI and `/predict` inference endpoint.
- `model/model.py` — CNN training script (ImageDataGenerator + Keras Sequential model).
- `templates/index.html` — Image upload and prediction frontend.
- `static/style.css` — Stylesheet placeholder.
- `plant_image_classification_model_final.keras` — Trained Keras model (tracked with Git LFS).

## Setup & Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000` in your browser and upload a plant image.

## Training

Update `dataset_dir` in `model/model.py` to point to your local dataset directory, then run:

```bash
python model/model.py
```
