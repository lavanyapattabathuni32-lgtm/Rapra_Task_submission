# Sentiment Analysis Using TF-IDF and Logistic Regression

## Overview
This project implements a **text-based sentiment analysis system** using **TF-IDF vectorization** combined with **Logistic Regression**. The system trains on labeled text data to predict the sentiment of unseen text, generating predictions for a test dataset.

---

## Workflow

The workflow of this system can be broken down into the following steps:

1. **Loading the Data**
   - Three CSV datasets are used:
     - `train.csv` → Training data with text and labels.
     - `dev.csv` → Development/validation set.
     - `test.csv` → Unlabeled test set.
   - Example structure:
     ```csv
     text,label
     I love this product,1
     This is terrible,0
     ```

2. **Preprocessing Text**
   - All text is preprocessed to normalize and clean it:
     - Convert to lowercase and strip whitespace.
     - Remove URLs.
     - Remove punctuation and numbers.
   - Preprocessing ensures the text is clean for TF-IDF vectorization.

3. **Building the Pipeline**
   - The model pipeline consists of **TF-IDF Vectorizer** followed by **Logistic Regression**.

   **TF-IDF Vectorizer Configuration:**
   - `max_features=20000` → Capture up to 20,000 features.
   - `ngram_range=(1,3)` → Include unigrams, bigrams, and trigrams.
   - `min_df=3` → Ignore very rare words.
   - `max_df=0.9` → Ignore very common words.
   - `sublinear_tf=True` → Use sublinear term frequency scaling.

   **Logistic Regression Configuration:**
   - `max_iter=4000` → Ensure convergence.
   - `class_weight='balanced'` → Handle class imbalance.
   - `C=2.0` → Regularization parameter.
   - `solver='liblinear'` → Optimizer suitable for small datasets.

4. **Training the Model**
   - The pipeline is trained on the training set (`train.csv`) using the `fit` method.

5. **Evaluation**
   - Predictions are made on the development set (`dev.csv`).
   - Metrics computed:
     - **Accuracy** → Proportion of correctly predicted labels.
     - **F1 Score** → Balance between precision and recall.
   - Example:
     ```
     Dev Accuracy: 0.87
     Dev F1: 0.86
     ```

6. **Predictions on Test Set**
   - The trained model predicts labels for the test dataset (`test.csv`).
   - The results are stored in a DataFrame with columns `text` and `label`.

7. **Saving the Predictions**
   - The predictions are saved as `sentiment_submission.csv` in the `submission` folder.
   - Example structure:
     ```csv
     text,label
     I love this product,1
     This is terrible,0
     ```

---

## Key Components Used

1. **Python Libraries**
   - `pandas` → Load and manipulate datasets.
   - `re` → Preprocessing text using regular expressions.
   - `sklearn` → For machine learning components:
     - `TfidfVectorizer` → Convert text to numerical vectors.
     - `LogisticRegression` → Train classification model.
     - `Pipeline` → Combine preprocessing and model.
     - `accuracy_score`, `f1_score` → Evaluate model performance.

2. **Preprocessing Techniques**
   - Lowercasing and stripping whitespace.
   - Removing URLs, punctuation, and numbers.
   - Preprocessing ensures better feature representation for TF-IDF.

3. **Model Pipeline**
   - TF-IDF Vectorizer → Logistic Regression.
   - Enables seamless transformation and training in one step.

4. **Data Storage**
   - Input datasets: CSV files (`train.csv`, `dev.csv`, `test.csv`).
   - Output predictions: `sentiment_submission.csv`.

---

## System Flow (Summary)

1. Load datasets (`train.csv`, `dev.csv`, `test.csv`).
2. Preprocess all text:
   - Lowercase
   - Remove URLs
   - Remove punctuation and numbers
3. Build TF-IDF + Logistic Regression pipeline.
4. Train the pipeline on the training dataset.
5. Evaluate on development set and print metrics.
6. Predict labels for the test dataset.
7. Save predictions to CSV file for submission.

---

## Output Example

```csv
text,label
I love this product,1
This is terrible,0
Not bad,1
Could be better,0
```

---

## Notes
- The pipeline uses **n-grams** up to trigrams to capture contextual information.
- `sublinear_tf` helps improve model performance on high-frequency words.
- `class_weight='balanced'` ensures model handles imbalanced datasets effectively.
- Can be extended to include other preprocessing steps like stopword removal or lemmatization.
- TF-IDF + Logistic Regression provides a simple yet effective baseline for text classification tasks.

