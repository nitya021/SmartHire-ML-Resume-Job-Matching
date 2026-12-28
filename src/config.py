"""Project paths and configuration constants using relative project root."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_INTERIM_DIR: Path = DATA_DIR / "interim"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"

# Raw dataset paths (relative to PROJECT_ROOT)
# Note: On disk the resume CSV uses capital "R" in "UpdatedResumeDataSet.csv".
RESUME_DATASET_PATH: Path = DATA_RAW_DIR / "resume_dataset" / "UpdatedResumeDataSet.csv"
NAUKRI_JOBS_PATH: Path = DATA_RAW_DIR / "naukri_jobs" / "naukri_com-job_sample.csv"
LINKEDIN_POSTINGS_PATH: Path = DATA_RAW_DIR / "linkedin_jobs" / "postings.csv"

# Common job corpus schema (Section 7 / project specification)
COMMON_JOB_COLUMNS: list[str] = [
    "title",
    "company",
    "location",
    "skills",
    "description",
    "experience",
]

# Interim dataset output paths
INTERIM_RESUMES_PATH: Path = DATA_INTERIM_DIR / "resumes_cleaned.csv"
INTERIM_NAUKRI_PATH: Path = DATA_INTERIM_DIR / "naukri_standardized.csv"
INTERIM_LINKEDIN_PATH: Path = DATA_INTERIM_DIR / "linkedin_standardized.csv"

# Processed dataset output paths
PROCESSED_RESUMES_PATH: Path = DATA_PROCESSED_DIR / "resumes_clean.csv"
PROCESSED_NAUKRI_PATH: Path = DATA_PROCESSED_DIR / "jobs_naukri_clean.csv"
PROCESSED_LINKEDIN_PATH: Path = DATA_PROCESSED_DIR / "jobs_linkedin_clean.csv"

# Model artifacts directory
MODELS_DIR: Path = PROJECT_ROOT / "models"
CLASSIFIER_MODEL_PATH: Path = MODELS_DIR / "classifier.pkl"
TFIDF_VECTORIZER_PATH: Path = MODELS_DIR / "tfidf_vectorizer.pkl"

# Reports directory
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
PREPROCESSING_REPORT_MD: Path = REPORTS_DIR / "preprocessing_report.md"
PREPROCESSING_REPORT_JSON: Path = REPORTS_DIR / "preprocessing_report.json"
CLASSIFIER_REPORT_MD: Path = REPORTS_DIR / "resume_classifier_report.md"
CLASSIFIER_REPORT_JSON: Path = REPORTS_DIR / "resume_classifier_results.json"
RECOMMENDER_REPORT_MD: Path = REPORTS_DIR / "recommender_report.md"
RECOMMENDER_REPORT_JSON: Path = REPORTS_DIR / "recommender_results.json"
CLUSTERING_REPORT_MD: Path = REPORTS_DIR / "clustering_topics_report.md"
CLUSTERING_REPORT_JSON: Path = REPORTS_DIR / "clustering_topics_results.json"
FIT_PREDICTOR_REPORT_MD: Path = REPORTS_DIR / "fit_predictor_report.md"
FIT_PREDICTOR_REPORT_JSON: Path = REPORTS_DIR / "fit_predictor_results.json"
FIT_PREDICTOR_MODEL_PATH: Path = MODELS_DIR / "fit_predictor.pkl"
EVALUATION_REPORT_MD: Path = REPORTS_DIR / "evaluation_summary.md"
EVALUATION_REPORT_JSON: Path = REPORTS_DIR / "evaluation_summary.json"

# Core LinkedIn columns relevant for matching/inspection benchmarking
LINKEDIN_CORE_COLUMNS: list[str] = [
    "job_id",
    "company_name",
    "title",
    "description",
    "location",
    "formatted_experience_level",
    "skills_desc",
    "min_salary",
    "med_salary",
    "max_salary",
    "normalized_salary",
    "pay_period",
    "currency",
    "compensation_type",
    "formatted_work_type",
    "remote_allowed",
]

DEFAULT_CHUNKSIZE: int = 25_000

