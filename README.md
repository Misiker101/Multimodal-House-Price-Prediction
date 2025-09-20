# House Price Estimation Deep Learning

This project implements a multimodal deep learning model to predict house prices using both structured numerical data and image data. The model is built using TensorFlow and combines a Convolutional Neural Network (CNN) for image feature extraction with a Multi-Layer Perceptron (MLP) for numerical data.

## Dataset

The model uses a publicly available dataset that includes structured information about houses (e.g., number of bedrooms, bathrooms, and square footage) and corresponding images. The model is trained on the `Houses-dataset-master` dataset, which includes both a `.txt` file for numerical information and a directory of images for each house.

* **Source:** Download the dataset from this link: https://github.com/emanhamed/Houses-dataset
* **Description:** The dataset consists of a `Houses-Dataset` folder. Inside this folder, there is a `HousesInfo.txt` file containing the numerical data and a collection of subfolders containing images for each house.
* **Usage:** After downloading, ensure the `Houses-dataset-master` folder is placed in a folder named `datasets` within the root of the project. The notebook is configured to read the data from the `datasets/Houses-dataset-master` path.


## Model Architecture

The model uses a parallel architecture to handle the two different data types.

* **Image Sub-network (CNN):** A Convolutional Neural Network processes the house images to learn visual features. This network consists of `Conv2D` and `MaxPooling2D` layers followed by a `Flatten` layer to convert the feature maps into a single vector.
* **Numerical Sub-network (MLP):** A simple Multi-Layer Perceptron processes the structured numerical data. This network consists of `Dense` layers.
* **Concatenation & Final Prediction:** The outputs from both the CNN and MLP are concatenated and fed into a final `Dense` layer to produce the predicted house price.

## Features

* **Multimodal Integration:** The model effectively combines two distinct data types (images and numerical features) to improve prediction accuracy.
* **Data Preprocessing:** The notebook includes all necessary steps to preprocess both image data and structured data, including image resizing and numerical feature scaling using `StandardScaler`.
* **Reusable Model:** The trained model is saved, allowing for future use without the need to retrain.
* **Predictive Inference:** A dedicated section shows how to load the saved model and make a prediction on a new data point.

## Usage

To run this project, follow these steps:

1.  **Download the Dataset:** Download the dataset from the provided link and place the `Houses-Dataset` folder inside a new directory named `datasets` in your project's root.
2.  **Install Dependencies:** Ensure you have the required libraries installed. You can install them using pip:
    ```bash
    pip install numpy pandas tensorflow scikit-learn
    ```
3.  **Run the Notebook:** Open the `house_estimation.ipynb` file in a Jupyter environment.
4.  **Execute Cells:** Run all the cells in the notebook sequentially. The model will train, and the final cells will demonstrate how to make a prediction.