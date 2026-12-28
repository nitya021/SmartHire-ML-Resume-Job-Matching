# SmartHire — Resume Classifier Evaluation Report

Executed from [`notebooks/02_resume_classifier.ipynb`](../notebooks/02_resume_classifier.ipynb).

## 1. Setup & Leakage Prevention

- **Dataset:** `data/processed/resumes_clean.csv` (**166 unique resumes**, **25 categories**, 0 missing, 0 duplicates)
- **Class imbalance:** min **3** (`PMO`), median **6.0**, max **13** (`Java Developer`), ratio **4.33×**
- **CV strategy:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` (bounded by `PMO` having 3 samples)
- **Leakage prevention:** `TfidfVectorizer` fit separately inside each training fold using `scikit-learn` `Pipeline`

## 2. Model Comparison (3-Fold Stratified CV, `class_weight='balanced'`)

| Model | OOF Accuracy | OOF Macro Precision | OOF Macro Recall | OOF Macro-F1 | OOF Weighted-F1 | Fold Acc (mean ± std) | Fold Macro-F1 (mean ± std) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Logistic Regression | 0.8735 | 0.8662 | 0.8552 | **0.8398** | 0.8559 | 0.8738 ± 0.0378 | 0.8325 ± 0.0558 |
| SVM (LinearSVC) | 0.8554 | 0.8554 | 0.8272 | **0.8196** | 0.8391 | 0.8556 ± 0.0284 | 0.7997 ± 0.0340 |
| Random Forest | 0.7590 | 0.8073 | 0.7211 | **0.7319** | 0.7481 | 0.7596 ± 0.0871 | 0.6946 ± 0.1046 |

### Class-Weighting Sensitivity (OOF)

| Model | Unweighted Acc | Balanced Acc | Unweighted Macro-F1 | Balanced Macro-F1 | Δ Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.3313 | 0.8735 | 0.1770 | 0.8398 | +0.6628 |
| Random Forest | 0.6325 | 0.7590 | 0.5627 | 0.7319 | +0.1692 |
| SVM (LinearSVC) | 0.8313 | 0.8554 | 0.7712 | 0.8196 | +0.0484 |

## 3. Selected Model: **Logistic Regression**

- **Selection rationale:** Highest OOF Macro-F1 (`0.8398`), highest fold-mean Macro-F1 (`0.8325`), and highest OOF Accuracy (`0.8735`). Also exposes native `predict_proba()` confidence scores useful for downstream integration.
- **Total out-of-fold misclassifications:** **21 / 166** (12.7%)
- **Full refit vocabulary size:** `40,620` features

### Saved Artifacts

- `models/tfidf_vectorizer.pkl`
- `models/classifier.pkl`
- `reports/figures/09_classifier_model_comparison.png`
- `reports/figures/10_classifier_confusion_matrix.png`
- `reports/figures/11_classifier_per_class_f1.png`

### Top Misclassification Pairs (True → Predicted)

- `3×` **Testing** → Electrical Engineering
- `2×` **Web Designing** → Java Developer
- `2×` **Web Designing** → DotNet Developer
- `2×` **DevOps Engineer** → Database
- `1×` **Testing** → Java Developer
- `1×` **Testing** → Automation Testing
- `1×` **SAP Developer** → ETL Developer
- `1×` **Network Security Engineer** → Database
- `1×` **Mechanical Engineer** → Operations Manager
- `1×` **DevOps Engineer** → Python Developer
- `1×` **DevOps Engineer** → Automation Testing
- `1×` **Database** → Data Science
- `1×` **Business Analyst** → Automation Testing
- `1×` **Blockchain** → Data Science
- `1×` **Automation Testing** → Electrical Engineering

### Per-Class Classification Report (Logistic Regression, OOF)

```text
                           precision    recall  f1-score   support

                 Advocate       1.00      1.00      1.00        10
                     Arts       1.00      0.83      0.91         6
       Automation Testing       0.67      0.86      0.75         7
               Blockchain       1.00      0.80      0.89         5
         Business Analyst       1.00      0.83      0.91         6
           Civil Engineer       1.00      1.00      1.00         6
             Data Science       0.83      1.00      0.91        10
                 Database       0.77      0.91      0.83        11
          DevOps Engineer       1.00      0.43      0.60         7
         DotNet Developer       0.78      1.00      0.88         7
            ETL Developer       0.83      1.00      0.91         5
   Electrical Engineering       0.56      1.00      0.71         5
                       HR       1.00      1.00      1.00        10
                   Hadoop       1.00      1.00      1.00         7
       Health and fitness       1.00      1.00      1.00         6
           Java Developer       0.81      1.00      0.90        13
      Mechanical Engineer       1.00      0.80      0.89         5
Network Security Engineer       1.00      0.80      0.89         5
       Operations Manager       0.80      1.00      0.89         4
                      PMO       0.75      1.00      0.86         3
         Python Developer       0.86      1.00      0.92         6
            SAP Developer       1.00      0.83      0.91         6
                    Sales       1.00      1.00      1.00         5
                  Testing       1.00      0.29      0.44         7
            Web Designing       0.00      0.00      0.00         4

                 accuracy                           0.87       166
                macro avg       0.87      0.86      0.84       166
             weighted avg       0.88      0.87      0.86       166
```

## 4. Limitations & Risks

- Only 166 unique resumes remain after deduplication (82.7% of raw rows were exact duplicates).
- Smallest class (PMO) has only 3 samples, capping stratified CV at 3 folds and leaving 1 test sample per fold.
- Single-sample errors shift per-class and macro-F1 noticeably; fold std should be considered alongside mean metrics.
- Raw resumes come from a single public dataset; generalization to unseen real-world formats/templates requires broader validation.
