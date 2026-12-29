# Indian Medicinal Plants Identifier

A Flask web application that identifies 40 species of Indian medicinal plants from uploaded images using a TensorFlow/Keras CNN model.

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
pip install flask tensorflow numpy pillow
python app.py
```

Open `http://localhost:5000` in your browser and upload a plant image.

## Training

Update `dataset_dir` in `model/model.py` to point to your local dataset directory, then run:

```bash
python model/model.py
```
