# Assignment 2 --- Stage 1: Sentiment Classification with Neural Language Models

## Repository Contents

-   `stage1_notebook.ipynb`: End-to-end training, validation, checkpoint
    saving, and `public_test.csv` evaluation.
-   `model_checkpoint/`: Saved model weights, tokenizer files, and
    metadata used for inference.
-   `public_test_predictions.csv`: Predictions (`id,predicted_label`) on
    `public_test.csv`.
-   `requirements.txt`: Python dependencies.

## Requirements

The project uses the following Python packages:

``` text
torch>=2.1.0
transformers>=4.40.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
```

## How to Run

1.  Create and activate a virtual environment.

2.  Run python -m venv .venv in the cmd

3.   run .venv\Scripts\python.exe -m pip install --upgrade pip in the termnial

4.  .venv\Scripts\python.exe -m pip install -r requirements.txt

5. Open `stage1_notebook.ipynb` in Jupyter Notebook or JupyterLab.

6. Run the notebook cells to train and validate the model,
    save the checkpoint, and generate predictions for `public_test.csv`.

## Output

The prediction file is saved as `public_test_predictions.csv` with the
columns:

-   `id`
-   `predicted_label`

Make sure the input dataset (`public_test.csv`) is available at the file
path expected by the notebook.
