# Fashion-MNIST Classification with Neural Networks

This project focuses on image classification using the **Fashion-MNIST** dataset. Two different neural network models are implemented and compared: a fully connected neural network (MLP) and a Convolutional Neural Network (CNN).

## Dataset

The project uses the Fashion-MNIST dataset, which contains 70,000 grayscale images of clothing items.

- 60,000 training images
- 10,000 test images
- Image size: 28 × 28 pixels
- 10 different classes

The classes are:

- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

## Data Preprocessing

The pixel values are normalized from `0-255` to `0-1` before training.

For the CNN model, the images are reshaped to:

`28 × 28 × 1`

## Models

### 1. Fully Connected Neural Network (MLP)

The first model is a fully connected neural network consisting of:

- Flatten layer
- Four Dense layers with 256 neurons
- ReLU activation
- Softmax output layer with 10 classes
- Adam optimizer

The model is trained for **500 epochs** with a batch size of **512**.

### 2. Convolutional Neural Network (CNN)

The second model is a CNN designed to learn spatial features from the input images.

The architecture includes:

- Conv2D with 64 filters and a 5×5 kernel
- MaxPooling
- Conv2D with 128 filters and a 3×3 kernel
- MaxPooling
- Flatten
- Two Dense layers with 128 neurons
- Softmax output layer with 10 classes

The CNN is trained for **50 epochs** with a batch size of **512** using the Adam optimizer.

## Model Comparison

The training and validation accuracy and loss of both models are visualized and compared.

The main goal of this project is to compare the performance of a fully connected neural network and a CNN on an image classification task.

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
fashion-mnist-cnn/
│
├── fashion_mnist_cnn_classification.py
├── fashion_mnist_cnn_Classification.ipynb
├── requirements.txt
├── README.md
└── .gitignore