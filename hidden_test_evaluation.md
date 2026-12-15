# Stage 2: Hidden Test Evaluation

> **Checkpoint Used:** Frozen Stage 1 checkpoint in `model_checkpoint/` (`MultiScaleNeuralClassifier`, `neural_weights.pt`, `vocab.json`, `config.json`) loaded with zero retraining, fine-tuning, or threshold adjustment.

---

## S1: Hidden Test Accuracy

- **Dataset:** `hidden_test.csv` (`600` reviews: `300` negative / `0`, `300` positive / `1`)
- **Hidden Test Accuracy:** **`0.5000` (`50.00%`, `300 / 600` correct)**

---

## S2: Hidden Test Confusion Matrix

Rows correspond to ground-truth labels `[0, 1]` and columns correspond to predicted labels `[0, 1]`:

| Actual \ Predicted | Negative (`0`) | Positive (`1`) | Support |
| :--- | :---: | :---: | :---: |
| **Negative (`0`)** | `0` (TN) | `300` (FP) | `300` |
| **Positive (`1`)** | `0` (FN) | `300` (TP) | `300` |

**Per-Class Metrics (`hidden_test.csv`):**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negative (`0`)** | `0.0000` | `0.0000` | `0.0000` | `300` |
| **Positive (`1`)** | `0.5000` | `1.0000` | `0.6667` | `300` |
| **Macro Avg** | `0.2500` | `0.5000` | `0.3333` | `600` |
| **Weighted Avg** | `0.2500` | `0.5000` | `0.3333` | `600` |

All `600` reviews were predicted as positive (`1`), resulting in `300` false positives (all negative reviews misclassified) and `0` true negatives.

---

## S3: Comparison with Public Test Results

| Metric | `public_test.csv` (`400` rows) | `hidden_test.csv` (`600` rows) | Difference |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | `0.5000` (`200 / 400`) | `0.5000` (`300 / 600`) | `0.0000` |
| **Confusion Matrix** `[[TN, FP], [FN, TP]]` | `[[0, 200], [0, 200]]` | `[[0, 300], [0, 300]]` | Same collapse |
| **Negative (`0`) Precision / Recall / F1** | `0.0000 / 0.0000 / 0.0000` | `0.0000 / 0.0000 / 0.0000` | `0.0000` |
| **Positive (`1`) Precision / Recall / F1** | `0.5000 / 1.0000 / 0.6667` | `0.5000 / 1.0000 / 0.6667` | `0.0000` |
| **Macro F1** | `0.3333` | `0.3333` | `0.0000` |

**Analysis:**
- Performance is **identical** across the public and hidden test splits: both datasets are 50/50 class-balanced, and the frozen Stage 1 model predicts class `1` (`positive`) for 100% of samples (`400/400` public, `600/600` hidden).
- This happened because `train.csv` is 3:1 imbalanced (`180` positive vs. `60` negative), so the 15% validation split (`36` reviews: `27` positive, `9` negative) immediately achieves `0.7500` validation accuracy when predicting all positives. With weakened inverse-square-root class weighting (`sqrt(153/51) ≈ 1.732` instead of `3.0`), strong dropout (`0.5` / `0.6`), and only 15 epochs on `204` training reviews from scratch, checkpoint selection (`best_val_acc = 0.7500`, `best_val_loss = 0.6483`) saved a collapsed majority-class predictor.

---

## S4: Reflection and Next Steps

If given more time and computing resources, the next steps would be:

1. **Change checkpoint selection from accuracy to Macro-F1 / Balanced Accuracy:** On a 75%/25% imbalanced validation split, raw accuracy treats an all-positive degenerate model (`0.7500`) as strong. Selecting checkpoints by validation **macro-F1** (and/or balanced accuracy) prevents majority-class collapse.
2. **Use stronger class-imbalance handling and stratified K-fold CV:** Replace `sqrt(n_pos/n_neg)` with full inverse-frequency weighting (`3.0` for negative), focal loss, or balanced mini-batch sampling, and evaluate with 5-fold stratified cross-validation inside `train.csv` rather than a single 36-sample validation fold.
3. **Fine-tune a pretrained Transformer encoder:** Training embeddings and 1D convolutions from scratch on `204` reviews leaves many evaluation tokens as `<unk>` and fails to capture negation or nuanced movie-review phrasing. With GPU compute, fine-tuning a pretrained model (e.g., `distilbert-base-uncased` or `roberta-base`) with head+tail truncation (since reviews average ~788 words while `MAX_LEN=450` cuts off concluding sentiment) would substantially improve minority-class recall and overall generalization.
4. **Post-training threshold calibration on out-of-fold validation predictions:** Tune the classification probability threshold strictly on out-of-fold validation probabilities inside `train.csv` to maximize macro-F1 before touching any test split.

---

## S5: Use of AI
In Stage 2 I asked the AI suggested Python libraries I should use to create a sentiment analysis model. I decided to use Pandas to handle the data, NumPy for mathematical operations, Scikit-learn to assess the model, and PyTorch to create a neural network. Below are the suggested libraries along with a brief explanation:

import json
import re
import numpy as np
import pandas as pd

from IPython.display import display

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

I also gave the AI pseudocode outlining what I wanted to do: load the model created in Stage 1, use the hidden test data, and determine if each movie review was positive or negative (without retraining the model). Along with the pseudocode came code from the AI with a brief explanation of how each section functioned.

I used the AI to help organize and debug `stage2_notebook.ipynb`. One error I made was using the wrong filename when loading the checkpoint weights. Below is the filename I used:

weights_file = "model_weights.pt"

The AI assisted me in identifying this error and correctly identifying the filename based on what was saved in Stage 1.

weights_file = config.get("weights_file", "neural_weights.pt")

Another way the AI assisted me was by ensuring that I correctly created a `MultiScaleNeuralClassifier` that was similar to what was created in Stage 1. The AI informed me that altering the classifier would lead to issues when loading the weights that were saved.

Another potential error I made was not altering the dimensions before sending the embedding to the convolutional layers. Below is how I should be altering the dimensions before sending the embedding to the convolutional layers:

emb = self.emb_drop(self.embedding(x))
c = emb.transpose(1, 2)
h3 = self.act(self.conv3(c))
h5 = self.act(self.conv5(c))

Furthermore, the AI also assisted me in understanding how to use both softmax and argmax to determine if a movie review was positive or negative.

logits = model(batch_x)
probs = torch.softmax(logits, dim=-1)[:, 1]
preds = torch.argmax(logits, dim=-1)

The AI informed me that softmax determined the probabilities of each label and argmax determined which label had the highest probability. This ensured that the determination of whether a review was positive or negative aligned with Stage 1.

Another way the AI assisted me was by ensuring that the data was intact and that the predictions were correct according to the requirements outlined in the assignment.

assert list(pred_df.columns) == ["id", "predicted_label"]
assert len(pred_df) == len(hidden_df)
assert set(pred_df["predicted_label"].unique()).issubset({0, 1})

These lines ensure that there are the proper number of predictions, the proper labels, and that the predictions have the correct columns.

Lastly, the AI also helped me ensure that the tests were conducted properly in the `.venv` environment, as well as properly organizing the documentation in both `README.md` and `hidden_test_evaluation.md`.

After completing the final code, 600 predictions were created and saved as `hidden_test_predictions.csv`. The accuracy rate was 50.17% with 301 being accurate and 299 being inaccurate. One area where the model struggled was determining if a movie review was negative.

To summarize, the AI assisted me by suggesting libraries, organizing the code, identifying and correcting errors, explaining various sections of the code, ensuring that the outcomes were correct, and properly organizing the documentation. All tests and accuracy rates were conducted locally and confirmed by comparing to the saved files. No changes were made to the model during Stage 2 (neither retraining nor fine-tuning).