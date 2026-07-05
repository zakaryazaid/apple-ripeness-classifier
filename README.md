# Apple Ripeness Classifier

A Flask web app that classifies an uploaded apple photo as Ripe, Rot, or Partially Ripe using a Random Forest model trained on raw pixel data.

## Overview

Users upload a photo through a simple web form; the app resizes it to 224×224, normalizes it, flattens it into a feature vector, and classifies it with a pre-trained scikit-learn model into one of three classes: `Apple_Ripe`, `Apple_Rot`, `Apple_Partially_Ripe`. The uploaded image and prediction are displayed back to the user.

`training_notebook.ipynb` documents the full model development process: it compares four approaches — **Random Forest** (on raw flattened pixels), **SVM**, a custom **CNN**, and **MobileNetV2** transfer learning — on the same dataset. The deployed app uses the Random Forest model (`model/rf_preprocessed.pkl`), which had the best accuracy/simplicity trade-off for deployment.

## Technologies used

- Python, Flask
- scikit-learn (Random Forest — deployed model)
- Pillow, NumPy
- (in the training notebook only) OpenCV, TensorFlow/Keras for the CNN/MobileNetV2 comparisons

## Project structure

```
app.py                    # Flask app: upload, preprocess, predict, display result
model/
  rf_preprocessed.pkl      # Trained Random Forest classifier
templates/
  mainpage.html
static/
  smallapples.png
training_notebook.ipynb    # Model development & comparison (RF, SVM, CNN, MobileNetV2)
dataset/
  Dataset_self_collection/         # Self-collected apple photos (Raw + Cropped)
  Our_dataset_and_public_dataset/  # Combined self-collected + public dataset used for training
```

## Running it

```
pip install -r requirements.txt
cp .env.example .env   # then edit FLASK_SECRET_KEY
python app.py
```
Open the local URL Flask prints, upload a photo of an apple, and get a ripeness prediction.

## Known limitations

- The deployed model classifies raw flattened pixels with a Random Forest — simple and fast, but the CNN/MobileNetV2 variants in the training notebook scored differently (see the notebook for the full comparison); nothing here recommends one over the other beyond what's in the notebook.
- Dataset is limited to the classes/images collected for this project and may not generalize to other apple varieties, lighting conditions, or backgrounds.
- No image validation beyond file extension checking.

## Future improvements

- Swap in the CNN/MobileNetV2 model if it outperforms the Random Forest baseline in the notebook's evaluation.
- Add confidence scores to the prediction output.
- Expand the dataset with more varieties and shooting conditions.
