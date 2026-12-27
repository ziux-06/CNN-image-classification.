# Cat and Dog Image Classification Using CNN

## Project Overview

This project builds a **Convolutional Neural Network (CNN)** to classify images into two categories: **cats** and **dogs**. It uses TensorFlow/Keras to load images from directory-based datasets, preprocess them, train a CNN, and visualize training and validation performance.

The implementation is provided in the Jupyter Notebook `Cat_and_dog_classification (1).ipynb`.

## Objectives

- Load cat and dog images from folders using TensorFlow/Keras.
- Resize images to a consistent size and process them in batches.
- Normalize pixel values.
- Build and train a CNN for binary image classification.
- Plot training/validation accuracy and loss to inspect model learning.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy (available through the TensorFlow/Python environment; not explicitly used in the notebook cells)
- Matplotlib
- Jupyter Notebook / Google Colab

## Dataset Structure

The notebook uses `image_dataset_from_directory()` and infers labels from the subfolder names. Arrange the dataset in this structure:

```text
dataset/
├── train/
│   ├── cats/
│   └── dogs/
└── test/
    ├── cats/
    └── dogs/
```

The notebook currently points to Google Drive paths:

```python
/content/drive/MyDrive/CNN Project/archive (10)/train
/content/drive/MyDrive/CNN Project/archive (10)/test
```

Update these paths to match the location of your dataset before running the notebook. The folder names determine the class labels; ensure both splits use the same class-folder names.

## Workflow

### 1. Load the libraries

The notebook imports TensorFlow/Keras components for building the neural network and Matplotlib for plotting the training history.

### 2. Load the image datasets

`keras.utils.image_dataset_from_directory()` loads the training and test/validation images with:

- RGB color mode
- Image size: `256 × 256`
- Batch size: `32`
- Integer labels inferred from directory names

### 3. Normalize the images

The notebook divides pixel values by 255 and casts the images to `float32`, scaling pixel values to the range `0–1`.

### 4. Build the CNN model

The Sequential CNN contains:

- Three convolutional blocks with 32, 64, and 128 filters
- ReLU activation
- Batch normalization
- Max pooling
- A flatten layer
- Dense layers with 128 and 64 units
- Dropout layers with a rate of 0.1
- A final one-unit sigmoid output for binary classification

### 5. Compile and train

The model is compiled with:

- Optimizer: Adam
- Loss: Binary cross-entropy
- Metric: Accuracy

Training is configured for **10 epochs**, with the `test` directory passed as validation data.

### 6. Evaluate training progress

Matplotlib plots:
- Training accuracy against validation accuracy
- Training loss against validation loss

These plots help inspect learning progress and possible overfitting. The notebook does not include a separate test-set evaluation report or a saved model export.

## How to Run

1. Clone or download this repository.
2. Install the required packages:

   ```bash
   pip install tensorflow matplotlib jupyter
   ```

3. Arrange the dataset using the folder structure shown above.
4. Open the notebook in Jupyter or Google Colab.
5. If using Google Colab, mount Google Drive if your dataset is stored there.
6. Update the training and test directory paths in the dataset-loading cell.
7. Run all notebook cells.

## Example Prediction Interpretation

The final layer uses a sigmoid activation and produces a value between 0 and 1. A threshold (commonly `0.5`) can be used to map the output to one of the two classes. Confirm the class-index-to-folder mapping from the dataset loader before assigning the output to “cat” or “dog”.

## Notes and Limitations

- The notebook expects a binary dataset organized into class subfolders.
- The dataset source, image counts, and achieved accuracy are not specified in the notebook, so they are not reported here.
- The notebook uses the `test` folder as validation data during training. For an unbiased final evaluation, keep a separate test set that is not used for model selection.
- Consider data augmentation, more training data, regularization, or changes to model complexity if the learning curves indicate overfitting. Dropout and batch normalization are already included in the model.

## Future Improvements

- Add a separate final test evaluation with precision, recall, F1-score, and a confusion matrix.
- Add data augmentation.
- Save the trained model for reuse.
- Add a prediction function for classifying new images.
- Experiment with transfer learning models such as MobileNet or EfficientNet.

## Author

Add your name and contact/profile links here.
