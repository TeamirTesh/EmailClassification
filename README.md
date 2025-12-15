# Email Spam Classification Pipeline (TF-IDF + Linear SVM)

This repository contains a complete machine learning pipeline for email spam classification using traditional natural language processing techniques. The system processes raw email text, converts it into numerical features using TF-IDF, and classifies messages as spam or ham using a linear Support Vector Machine (SVM).

The focus of this project is on clarity, reproducibility, and sound ML pipeline design rather than black-box accuracy optimization.

---

## Pipeline Overview

The pipeline is implemented as a single executable script (src/spam_pipeline.py) and follows a standard machine learning workflow.

### Data Ingestion
Multiple labeled training datasets with slightly different schemas are loaded and normalized into a consistent format. An unlabeled test dataset is loaded separately and kept isolated from all evaluation steps.

### Preprocessing and Label Normalization
- Column names are standardized across datasets
- Text labels (ham, spam) are mapped to numeric values (0, 1)
- All training data is combined into a single corpus
- The test dataset is cleaned to match the training schema

### Feature Extraction
Email text is transformed into numerical vectors using TF-IDF with:
- English stop-word removal
- Lowercasing enabled
- Minimum document frequency threshold to reduce noise

This produces sparse, high-dimensional feature vectors well-suited for linear classifiers.

### Model Training and Validation
A Linear Support Vector Machine (LinearSVC) is used as the baseline classifier.
- The dataset is split into stratified training and validation sets
- Performance is evaluated using accuracy, precision, recall, F1 score, and a full classification report

Validation is performed without using any test labels to avoid data leakage.

### Hyperparameter Tuning
The regularization parameter C is tuned using 5-fold cross-validation via GridSearchCV.
- Optimization metric: F1 score
- Cross-validation is performed only on training data

### Final Training and Inference
After tuning, the final model is trained on all available labeled data. The trained model is then applied to the unseen test dataset, and predictions are saved for downstream use.

---

## Project Structure

email-spam-classifier/
├── README.md
├── requirements.txt
├── src/
│   └── spam_pipeline.py
├── data/
│   ├── spam_train1.csv
│   ├── spam_train2.csv
│   └── spam_test.csv
├── outputs/
│   └── spam_predictions.txt
└── notebook/
    └── Teshome_Spam.ipynb

---

## Running the Pipeline

From the project root directory, install dependencies and run the pipeline:

pip install -r requirements.txt
python src/spam_pipeline.py

Running the script will:
- Execute preprocessing
- Train and validate the model
- Perform cross-validation
- Generate predictions in outputs/spam_predictions.txt

All paths are relative, and no external services are required.

---

## Colab / Notebook Version

The notebook/Teshome_Spam.ipynb file is the original Google Colab version of this project. It was used for initial experimentation, dataset inspection, and rapid iteration during development.

The standalone Python script (src/spam_pipeline.py) is a cleaned and refactored version of the notebook code with:
- All Colab-specific dependencies removed
- Explicit local data and output paths
- Reproducible execution outside the notebook environment

Keeping both versions reflects a common machine learning workflow: exploration in notebooks, execution in scripts.

---

## Notes on Design Choices

- Test labels are never used for evaluation to prevent data leakage
- Validation performance is reported using a stratified split
- A linear SVM was chosen for its strong performance on high-dimensional sparse text features
- TF-IDF was selected for interpretability and efficiency

---

## Technologies Used

- Python
- NumPy
- Pandas
- scikit-learn