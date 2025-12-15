# Notebook (Google Colab) Version

This repository includes an exploratory Jupyter notebook version of the email spam classification pipeline located at:

notebook/Teshome_Spam.ipynb

The notebook was developed and executed in Google Colab and is intentionally environment-specific.

---

## Purpose of the Notebook

The notebook version was used for:
- Initial experimentation and iteration
- Inspecting datasets and intermediate results
- Rapid testing of preprocessing and model behavior
- Running the pipeline in a cloud environment

It prioritizes interactivity and convenience over portability.

---

## Google Colab Setup

The notebook:
- Mounts Google Drive
- Loads datasets directly from Google Drive paths
- Writes prediction outputs back to Drive

This allows the full pipeline to be executed without local setup, but requires the datasets to be present in the expected Drive location.

---

## Running the Notebook in Colab

1. Open Google Colab
2. Upload `notebook/Teshome_Spam.ipynb`
3. Ensure the datasets are available in Google Drive at the paths referenced in the notebook
4. Run the cells sequentially from top to bottom

If desired, file paths can be modified to use uploaded files instead of Drive-mounted paths.

---

## Relationship to the Pipeline Script

The standalone script located at `src/spam_pipeline.py` is a cleaned and refactored version of the notebook code.

Key differences:
- No Google Colab or Drive dependencies
- Uses relative paths for data and outputs
- Designed for reproducible execution from the command line

Both versions implement the same preprocessing, feature extraction, model training, validation, and inference logic.

This separation reflects a common machine learning workflow: exploration in notebooks, execution in scripts.