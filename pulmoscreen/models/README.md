# Model files

Place the two files exported by section 15 of the notebook here (or leave them in `outputs/models/`, the app looks in both):

- `pulmoscreen_model.joblib`
- `pulmoscreen_metadata.json`

They are produced by running `notebooks/lung_cancer_ml_project.ipynb` from top to bottom. The joblib file is tied to the scikit-learn version it was trained with (1.8.0, see `requirements.txt`).
