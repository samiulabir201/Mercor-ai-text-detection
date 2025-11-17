# Mercor AI Text Detection – Topic-Free Local Ensemble (1.0000 ROC-AUC)

This repository contains my solution for the **[Mercor AI Text Detection](https://www.kaggle.com/competitions/mercor-ai-text-detection)** competition, a research-focused challenge hosted by **Mercor Inc.** to advance the detection of AI-generated and otherwise inauthentic text in writing assessments.

> ✅ Final result: **ROC-AUC = 1.00000** on both the **public** and **private** leaderboards.  
> 📘 Kaggle solution notebook: https://www.kaggle.com/code/samiulislam180041221/notebooka9ce97add5?scriptVersionId=278138157

The core idea of this project is a **topic-free, local, CPU-friendly ensemble** that combines:
- rich stylometric & structural features,
- Benford-law style statistics over text-derived sequences, and
- sparse TF-IDF representations,

trained with multiple tree-based models and a calibrated meta-ensemble.

---

## Competition Overview

The competition provides a controlled benchmark dataset of anonymized writing samples from a standardized writing task. The goal is to predict whether a writing sample represents **cheating behavior** (`is_cheating`):

- `0` – **Not cheating** (authentic human writing)
- `1` – **Cheating** (AI-generated, heavily copy-pasted, or otherwise inauthentic)

Submissions are evaluated using the **Area Under the ROC Curve (ROC-AUC)** between predicted probabilities and ground-truth labels.

### Provided Columns

Each row in the dataset corresponds to one writing response:

- `id` – Unique identifier for each sample (e.g., `scr_81822029c661`)
- `topic` – The topic chosen by the writer
- `answer` – The written response (typically 50–300 words)
- `is_cheating` – Binary target (only in `train.csv`)

**Important:** This solution is explicitly **topic-free** – the model **ignores `topic`** and learns to distinguish AI vs human purely from stylistic and structural patterns in `answer`.

### Files

- `train.csv` – Labeled training samples (`id`, `topic`, `answer`, `is_cheating`)
- `test.csv` – Unlabeled test samples (`id`, `topic`, `answer`)

Participants must submit `is_cheating` probabilities for every `id` in `test.csv`. Final rankings are based on:

- Public leaderboard – ~30% of test data
- Private leaderboard – ~70% of test data (final score)

This repository contains the exact pipeline that achieved a **perfect ROC-AUC score of 1.00000** on both leaderboards.

---

## What Helped Most to Reach 1.00000 ROC-AUC

This section summarizes the end-to-end process and the key design choices that made the final solution so strong.

### 1. Data Population with Synthetic AI-Positive Samples

The most important step was **data population / augmentation**, especially on the **positive (cheating / AI) class**:

1. I used the **[LLM Detect AI-Generated Text](https://www.kaggle.com/competitions/llm-detect-ai-generated-text)** dataset as a source of additional AI vs human writing.
2. On top of that, I generated **synthetic AI-written answers** using the `gpt-20b-oss` model, specifically targeting the positive class.
3. These synthetic samples were mixed with the competition training data, with an emphasis on **enriching AI-style examples** so that the model could learn stylometric and structural signals of AI writing much more clearly.

The effect of this was two-fold:

- The positive class became **better represented** and **more diverse** in style and structure.
- The stylometric feature space (described below) became **near linearly separable** on the given Mercor test distribution.

### 2. Stylometric & Structural Feature Engineering

Next, I built a **large stylometric feature block** over the `answer` text. Key groups include:

- **Length & distribution stats**
  - Text length, word count, sentence count
  - Distributions of word length and sentence length (mean / std / median / min / max)
  - Sentence length “burstiness” and uniformity

- **Lexical richness**
  - Type–token ratio
  - Hapax legomena & dis legomena ratios
  - Yule’s K and related diversity measures

- **Punctuation patterns**
  - Counts and ratios for commas, periods, question/exclamation marks, colons, semicolons, quotes, apostrophes, dashes, ellipses, parentheses
  - Punctuation diversity

- **Casing, digits, and special characters**
  - Uppercase character ratio
  - ALLCAPS words, Title-Case words and their ratios
  - Digit counts/ratios
  - Special character counts

- **AI connector and formal vocabulary density**
  - Density of “AI connector” phrases such as _in conclusion, in summary, moreover, furthermore, as a result, on the other hand,_ etc.
  - Density of a curated **formal lexicon** e.g. _utilize, methodology, paradigm, leverage, therefore, subsequently_

- **Passive voice / hedging / disclaimers**
  - Simple passive voice patterns like “is made”, “was given”, “is described”, “by the”
  - AI disclaimer phrases like “as an AI”, “as a language model”, “I am unable to”

- **Pronoun usage & register (conceptually)**
  - Counts / ratios of 1st, 2nd, 3rd person pronouns (e.g., I, you, they)
  - These capture narrative perspective and interpersonal tone, which often differ between human and AI outputs.

- **Structure & readability**
  - Paragraph counts and average paragraph length
  - Sentence-start diversity
  - Reading difficulty, especially **Flesch Reading Ease**
  - Clause rate via subordinate conjunctions (`because`, `although`, `if`, etc.)

- **Repetition & frequency signals**
  - Number of repeated words
  - Maximum word frequency
  - Consecutive duplicates
  - Word-length uniformity

Together, these features capture the **style, register, and structure** of the writing—precisely where AI-generated text in this competition is easiest to separate from human text. They are also **interpretable**, which helps with debugging and understanding model behavior.

### 3. Benford’s-Law Stylometry

AI-generated text often has slightly different **leading-digit distributions** and **dispersion properties** in certain numeric sequences derived from text. To exploit this, I implemented **Benford’s-law-based features**:

- For each `answer`, I build sequences such as:
  - word lengths per token,
  - sentence lengths (number of words per sentence),
  - character length of the answer,
  - positions of punctuation marks in the character stream.
- For each sequence, I compute the distribution of the **first significant digit** and measure its deviation from the theoretical Benford distribution using:
  - **Chi-square distance**
  - **L1 distance**
  - **KL-divergence**
  - **Entropy**

On the augmented dataset and on the Mercor test set, these Benford-style signals were **very strong**, particularly for AI-generated answers. Combined with the extra synthetic positives, they helped the decision boundary to become almost **linearly separable** in parts of the feature space.

### 4. Large Stylometric Block + Sparse Text Features

All of the above stylometric / Benford features form a **dense numeric feature block**. This is then combined with **sparse text features**:

- Character n-gram TF-IDF (`char_wb`, 3–5 grams)
- Word n-gram TF-IDF (1–3 grams)
- A dedicated TF-IDF block over a small AI-connector vocabulary

In practice, each base model sees a concatenation of:

> `[char TF-IDF] + [word TF-IDF] + [AI connector TF-IDF] + [numeric stylometric + Benford block]`

This hybrid representation lets the models capture both **local lexical patterns** (n-grams) and **global structure / style** (numeric features).

### 5. Stacked Ensemble with Optimized Blending

Instead of relying on a single model, I **stacked several learners** and blended them optimally:

1. Train four different models with K-fold (in my final Mercor submission, I used **5-fold OOF**; the code here defaults to 10 folds and is configurable):
   - **LightGBM**
   - **XGBoost** (hist)
   - **CatBoost**
   - **Logistic Regression** on scaled features

2. For each fold, collect **out-of-fold (OOF) predictions** for each model.

3. Search for **optimal convex blending weights**:
   - Sample weight vectors from a Dirichlet distribution.
   - Blend model OOF predictions using these weights.
   - Compute ROC-AUC on the training labels.
   - Keep the weight vector that **maximizes OOF ROC-AUC**.

Each model picks up slightly different aspects of the stylometry. The optimized convex combination of their scores yields **stronger ranking performance** than any single model alone, and was crucial to reaching ROC-AUC 1.00000.

### 6. Inference-Time Post-processing & Calibration

The last piece of the puzzle is **calibration and smoothing** at inference time:

1. Average predictions across folds for each base model.
2. Blend base-model predictions using the learned ensemble weights.
3. Pass the blended score through an **Isotonic Regression** calibrator fitted on OOF predictions.
4. Apply a small smoothing mixture:

   ```python
   final_pred = 0.96 * p_calibrated + 0.04 * p_raw
   ```

Where:

- `p_raw` is the ensembled raw probability,
- `p_calibrated` is the isotonic-calibrated probability.

This provides **well-behaved probabilities** while preserving the excellent ranking quality that drives ROC-AUC. On the Kaggle private test set, this pipeline produced the final **1.00000 ROC-AUC** score.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── ai_human_detector/
│       ├── __init__.py
│       ├── features.py              # Stylometric + Benford features
│       ├── training_pipeline.py     # End-to-end training & bundle export
│       └── inference_pipeline.py    # Bundle-based inference
└── scripts/
    ├── train.py                     # CLI wrapper for training
    └── predict.py                   # CLI wrapper for inference
```

- **`features.py`** – reusable feature builders shared by training & inference.
- **`training_pipeline.py`** – implements the full fitting pipeline and bundle creation.
- **`inference_pipeline.py`** – loads a trained bundle and produces a Kaggle-ready submission.
- **`scripts/train.py`** – command-line entrypoint for training.
- **`scripts/predict.py`** – command-line entrypoint for inference.

---

## Installation

Clone the repo and create a virtual environment:

```bash
git clone https://github.com/<your-username>/mercor-ai-text-detection.git
cd mercor-ai-text-detection

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt` includes all necessary libraries:

- `numpy`, `pandas`, `scipy`
- `scikit-learn`
- `lightgbm`, `xgboost`, `catboost`
- `textblob` (optional sentiment features in training)
- `matplotlib`, `seaborn` (for local plots / diagnostics)
- `joblib`

---

## Usage

### 1. Training

The training script expects a CSV with at least:

- `answer`
- `is_cheating`

`topic` is ignored by design, but can be present in the file.

Example:

```bash
python scripts/train.py   --train-path /path/to/train_valid_merged.csv   --test-path  /path/to/test.csv   --bundle-output-path ai_human_detector_bundle_base.pkl   --submission-output-path submission_owner_safe_topic_free_local_base.csv
```

Key flags:

- `--train-path` – path to your Mercor training CSV.
- `--test-path` – path to Mercor `test.csv` (required if you want an immediate submission file).
- `--bundle-output-path` – where to save the trained model bundle.
- `--submission-output-path` – where to save the generated submission CSV.
- `--no-generate-submission` – if set, the script will **not** write a submission file; it will only train and save the bundle.

At the end of training you get:

- A bundle file (e.g. `ai_human_detector_bundle_base.pkl`).
- Optionally, a Kaggle-ready submission CSV.
- Console logs showing per-fold AUC and final OOF ensemble AUC.

### 2. Inference

Once you have a trained bundle, you can run inference on any Mercor-style `test.csv`:

```bash
python scripts/predict.py   --test-path /path/to/test.csv   --bundle-path ai_human_detector_bundle_base.pkl   --submission-path submission.csv
```

The inference pipeline will:

1. Build numeric stylometric + Benford features from `answer`.
2. Align numeric columns to the training feature set.
3. Apply stored TF-IDF vectorizers.
4. Run all stored folds of each base model (including LR with its fold-specific scaler).
5. Ensemble predictions using the learned weights.
6. Apply isotonic calibration + smoothing.
7. Save a `submission.csv` with columns:

   - `id`
   - `is_cheating` (predicted probability of cheating)

This is exactly the format required by the Mercor Kaggle competition.

### 3. Using the Library in a Notebook

You can also import the package and work directly in a notebook:

```python
from ai_human_detector import TrainingConfig, train_and_save_bundle, predict_from_bundle

# Training
cfg = TrainingConfig(
    train_path="/path/to/train_valid_merged.csv",
    test_path="/path/to/test.csv",
)
summary = train_and_save_bundle(cfg)
print(summary["best_oof_auc"], summary["weights"])

# Inference
pred_info = predict_from_bundle(
    test_path="/path/to/test.csv",
    bundle_path=summary["bundle_path"],
    submission_path="submission.csv",
)
print(pred_info["prediction_summary"])
```

---

## Reproducibility

- Random seed is configurable (default `42`) via `TrainingConfig` or `--seed` CLI flag.
- Number of cross-validation folds is configurable (`n_splits`).
  - In the Kaggle-winning run, I used **5-fold OOF**.
  - The code here defaults to 10 folds but can be changed for speed vs. stability.
- All important configuration values (seed, folds) are stored inside the model bundle’s `config`.

For full reproducibility, keep:

- The same training CSV (including any synthetic augmentation pipeline you apply)
- The same feature definitions (`features.py`)
- The same model hyperparameters in `training_pipeline.py`

---

## Acknowledgements

- **Mercor Inc.** for organizing the **AI Text Detection** competition and providing a high-quality benchmark dataset.
- The open-source communities behind **LightGBM**, **XGBoost**, **CatBoost**, **scikit-learn**, and **TextBlob**.
- The Kaggle community for sharing ideas and discussions around AI text detection and robust model evaluation.

If you use this repository as a starting point for your own work, a star or citation is always appreciated ⭐.
