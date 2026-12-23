# SmartHire – Resume-to-Job Matching & Career Guidance Engine

Industrial Machine Learning project scaffold following Section 7 of the internship project specification.

## Status

Initial directory structure and placeholder source files created. No datasets, ML implementations, or trained model artifacts have been added yet.

## Project Structure

```text
smarthire/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_resume_classifier.ipynb
│   ├── 03_recommender.ipynb
│   ├── 04_clustering_topics.ipynb
│   └── 05_fit_predictor.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── features/
│   │   ├── text_features.py
│   │   └── match_features.py
│   ├── models/
│   │   ├── classifier.py
│   │   ├── recommender.py
│   │   ├── clustering.py
│   │   └── fit_predictor.py
│   ├── parsing/
│   │   └── resume_parser.py
│   └── evaluate.py
├── models/
│   ├── classifier.pkl          (generated artifact - not yet created)
│   ├── tfidf_vectorizer.pkl    (generated artifact - not yet created)
│   └── fit_predictor.pkl       (generated artifact - not yet created)
├── app/
│   └── streamlit_app.py
├── reports/
│   ├── figures/
│   └── final_report.pdf        (generated report - not yet created)
└── tests/
    └── test_features.py
```
