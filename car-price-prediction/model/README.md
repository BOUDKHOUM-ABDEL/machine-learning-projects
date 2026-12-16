# Model files

The app needs these two files in this folder. Both are created by section 15 of the notebook (in its `outputs/` folder):

- `final_model.joblib` (about 6.7 MB in the executed run)
- `model_metadata.json`

`reference_quantiles.json` is already provided: it contains the out-of-fold error quantiles printed in section 11.4 of the executed notebook, used for the prediction ranges. If you retrain the model, update it with the values printed by your own run.

The pickled pipeline needs `car_utils.py` (in the repository root) and the same scikit-learn version as the one it was trained with (see `requirements.txt`).
