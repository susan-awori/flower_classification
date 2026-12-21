# CIFAR-10 Image Classifier

A Streamlit app that classifies uploaded images into one of the ten CIFAR-10
categories using a VGG16 transfer-learning model.

## Run the app

Use Python 3.13, then install the project dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Upload a JPG, PNG, or WebP image to see the preview, predicted class,
confidence, and probability chart. The model accepts non-RGB images by
converting them to RGB. Invalid image files are reported in the app.

## Train and evaluate

The CIFAR-10 data is downloaded by Keras and is not stored in this repository.
To train a new model and evaluate it:

```powershell
python -m scripts.load_dataset
python -m scripts.train
python -m scripts.evaluate
```

The training script uses a balanced subset of 2,000 training images for three
epochs to keep CPU training practical. It downloads the ImageNet VGG16 weights
on its first run and saves the trained model and class labels under `model/`.

The checked-in model reached **70.90% test accuracy** on a balanced subset of
1,000 CIFAR-10 test images (100 images per class). This is subset accuracy, not
an evaluation over the full 10,000-image test set.

## How it works

- `dataset.py` loads CIFAR-10 and selects balanced class samples.
- `preprocessing.py` converts uploaded images to RGB, resizes images to 96×96,
  and applies the same VGG16 preprocessing during training and prediction.
- `model.py` freezes the ImageNet-pretrained VGG16 base and adds a small dense
  classifier for the ten CIFAR-10 classes.
- `scripts/train.py` trains and saves the model; `scripts/evaluate.py` reports
  test-subset accuracy.
- `streamlit_app.py` loads the saved model once with `st.cache_resource` and
  runs a prediction whenever an image is uploaded.
