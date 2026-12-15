# Assignment 2 — Sentiment Classification with Neural Language Models

## Repository Contents

- `stage1_notebook.ipynb`: End-to-end Stage 1 training (`MultiScaleNeuralClassifier`) and validation on `train.csv` (240 reviews), checkpoint saving to `model_checkpoint/`, and evaluation on `public_test.csv` (400 reviews).
- `stage2_notebook.ipynb`: Stage 2 inference and self-evaluation loading the frozen checkpoint from `model_checkpoint/` (no retraining or fine-tuning) and evaluating `hidden_test.csv` (600 reviews).
- `model_checkpoint/`: Saved Stage 1 model checkpoint (`neural_weights.pt`, `vocab.json`, `config.json`).
- `train.csv`: Training dataset (240 reviews: 180 positive, 60 negative).
- `public_test.csv`: Stage 1 public evaluation dataset (400 reviews: 200 positive, 200 negative).
- `hidden_test.csv`: Stage 2 hidden evaluation dataset (600 reviews: 300 positive, 300 negative).
- `public_test_predictions.csv`: Stage 1 predictions (`id,predicted_label`) on `public_test.csv`.
- `hidden_test_predictions.csv`: Stage 2 predictions (`id,predicted_label`) on `hidden_test.csv`.

## Requirements

The notebooks use Python 3.12 (`.venv`) and the following packages:

- `torch`
- `scikit-learn`
- `pandas`
- `numpy`

Install them into `.venv` with:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn torch
```

## How to Run

### Stage 1 (Training & Public Test Evaluation)
1. Ensure `train.csv` and `public_test.csv` are in the workspace root.
2. Open `stage1_notebook.ipynb` and select the `.venv` kernel.
3. Run all cells to train the classifier, save `model_checkpoint/` (`neural_weights.pt`, `vocab.json`, `config.json`), and generate `public_test_predictions.csv`.

### Stage 2 (Hidden Test Evaluation)
1. Ensure `hidden_test.csv` and `model_checkpoint/` are in the workspace root.
2. Open `stage2_notebook.ipynb` and select the `.venv` kernel.
3. Run all cells to load the frozen Stage 1 checkpoint, generate `hidden_test_predictions.csv`, and print the accuracy, confusion matrix, and classification report.

## Output & Recorded Results

Both prediction files use the schema:

- `id`
- `predicted_label` (`0` = negative, `1` = positive)

Recorded evaluation metrics from the current checkpoint (`best_val_acc = 0.7500`, `best_val_loss = 0.6483` in `model_checkpoint/config.json`):

- **`public_test.csv`** (`stage1_notebook.ipynb`): Accuracy `0.5000` (`200/400`), confusion matrix `[[0, 200], [0, 200]]`.
- **`hidden_test.csv`** (`stage2_notebook.ipynb`): Accuracy `0.5000` (`300/600`), confusion matrix `[[0, 300], [0, 300]]`.
