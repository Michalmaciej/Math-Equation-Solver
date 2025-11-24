# Math Equation Solver

This project aims to solve math equations from handwritten input using a Transformer model. It involves parsing InkML files representing handwritten math symbols, converting them into feature vectors, and then using a sequence-to-sequence Transformer model to predict the corresponding LaTeX representation of the equation.

## Features and Functionality

*   **InkML Parsing:** Parses InkML files to extract stroke data representing handwritten math symbols.
*   **Data Preprocessing:** Converts raw stroke data into a sequence of feature vectors (Delta X, Delta Y, End-of-Stroke).
*   **Vocabulary Building:** Creates a vocabulary of LaTeX tokens from the training data.
*   **Transformer Model:** Implements a sequence-to-sequence Transformer model for predicting LaTeX representations.
*   **Data Normalization:** Normalizes stroke features to improve model performance.
*   **Dataset Creation:** Creates training, validation, and test datasets from the CROHME dataset.
*   **Model Training:** Trains the Transformer model using the prepared datasets.
*   **Model Evaluation:** Evaluates the trained model on a test dataset.

## Technology Stack

*   **Python:** Primary programming language.
*   **NumPy:** Used for numerical computations and array manipulation.
*   **TensorFlow/Keras:** Used for building and training the Transformer model.
*   **XML (ElementTree):** Used for parsing InkML files.
*   **Pickle:** Used for saving and loading Python objects (e.g., vocabulary).

## Prerequisites

Before running the code, ensure that you have the following installed:

*   Python 3.6 or higher
*   TensorFlow (version 2.x recommended)
*   NumPy
*   XML (usually included with Python)

You can install the necessary packages using pip:

```bash
pip install tensorflow numpy
```

## Installation Instructions

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/Michalmaciej/Math-Equation-Solver
    cd Math-Equation-Solver
    ```

2.  **Download the CROHME 2019 dataset:**

    The code expects the CROHME 2019 dataset to be located in a directory named `crohme2019/crohme2019/`.  Ensure the `train`, `valid`, and `test` subdirectories containing the InkML files are present. You'll also need the text files containing labels: `crohme2019_train.txt`, `crohme2019_valid.txt`, and `crohme2019_test.txt`. Put these text files into the same directory as the scripts (e.g. alongside `creating_datasets.py`).

## Usage Guide

The project consists of two main scripts:

1.  `creating_datasets.py`: This script preprocesses the CROHME dataset, creates training, validation, and test datasets, and saves them to disk.

2.  `transformer_model.py`: This script builds, trains, and evaluates the Transformer model.

### 1. Creating Datasets

To create the datasets, run the `creating_datasets.py` script:

```bash
python creating_datasets.py
```

This script will:

*   Load the CROHME dataset from the specified directory (`crohme2019/crohme2019/`).
*   Parse the InkML files and extract stroke data.
*   Build a vocabulary of LaTeX tokens.
*   Create training, validation, and test datasets.
*   Save the datasets and vocabulary to the `processed_data` directory as NumPy arrays and pickle files.

The script uses the following global variables for configuration, which you can modify within the script:

*   `TXT_ROOT_DIR = "./"`: The directory where label `.txt` files are located.
*   `INKML_ROOT_DIR = "crohme2019/crohme2019/"`: The directory containing the InkML files in `train`, `valid`, and `test` subdirectories.
*   `TRAIN_LABELS_FILE = 'crohme2019_train.txt'`
*   `VALID_LABELS_FILE = 'crohme2019_valid.txt'`
*   `TEST_LABELS_FILE = 'crohme2019_test.txt'`
*   `MAX_SEQUENCE_LENGTH = 120`: Maximum length of the token sequence (Y).
*   `MAX_POINTS_PER_FORMULA = 1000`: Maximum number of points in the feature sequence (X).

### 2. Training the Transformer Model

To train the Transformer model, run the `transformer_model.py` script:

```bash
python transformer_model.py
```

This script will:

*   Load the processed datasets and vocabulary from the `processed_data` directory.
*   Build the Transformer model.
*   Train the model using the training dataset.
*   Evaluate the model on the validation and test datasets.
*   Save the trained model to a file named `hmer_transformer.keras`.

The script uses the following global variables for configuration, which can be modified within the script:

*   `MAX_SEQUENCE_LENGTH = 120`: Maximum length of the token sequence (Y). Must match `creating_datasets.py`
*   `MAX_POINTS_PER_FORMULA = 1000`: Maximum number of points in the feature sequence (X). Must match `creating_datasets.py`
*   `EMBED_DIM = 256`: Embedding dimension.
*   `NUM_HEADS = 4`: Number of attention heads.
*   `FF_DIM = 512`: Feed-forward dimension.
*   `NUM_ENCODER_LAYERS = 3`: Number of encoder layers.
*   `NUM_DECODER_LAYERS = 3`: Number of decoder layers.
*   `data_dir='processed_data'`: The directory to find saved numpy and pickle files from `creating_datasets.py`

**Important Note:** The `transformer_model.py` script includes a workaround to address a "mutex lock failed" error that may occur on macOS systems when using TensorFlow with GPU acceleration.  The following lines are included to temporarily force TensorFlow to use the CPU:

```python
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['MLX_VISIBLE_DEVICES'] = ''
```

If you are not experiencing this error or are using a different operating system, you can comment out these lines to potentially improve performance by utilizing GPU acceleration. However, if you do encounter `mutex lock failed`, keep these lines uncommented.

## API Documentation

There is no explicit API. The code is designed to be run as scripts, as explained above.

## Contributing Guidelines

Contributions are welcome! To contribute to this project, please follow these steps:

1.  Fork the repository.
2.  Create a new branch for your feature or bug fix.
3.  Implement your changes and write tests.
4.  Submit a pull request.

## License Information

No license is specified for this project.  Please contact the repository owner for licensing details.

## Contact/Support Information

For questions or support, please contact the repository owner through GitHub.
