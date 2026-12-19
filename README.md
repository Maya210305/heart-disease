# Heart Disease Prediction: ML + Flask

Topic: predicting heart disease from clinical measurements.
Dataset: [Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (918 patients, 11 features, target `HeartDisease`).

## Run it

```bash
pip install -r requirements.txt
python download_data.py     # Step 1: needs a Kaggle API token (or download heart.csv manually into data/)
python train.py             # Steps 2-7: explore, preprocess, EDA, train, evaluate, save
python app.py               # Steps 8-9: open http://127.0.0.1:5000
```

## Project layout

| File | Purpose |
|------|---------|
| `download_data.py` | Downloads the dataset from Kaggle into `data/heart.csv` |
| `train.py` | Exploration, cleaning, EDA plots, model comparison, evaluation, saves the model |
| `app.py` | Flask app: `/` serves the form, `/predict` returns the prediction as JSON |
| `templates/index.html` | The input form and result display |
| `model/heart_model.joblib` | Created by `train.py` (full preprocessing + model pipeline) |
| `eda_plots/` | Created by `train.py` (5 EDA charts + evaluation chart) |

## Features

`Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`

## Design notes

- In this dataset, `Cholesterol = 0` (and one `RestingBP = 0`) means "not recorded", so those zeros are treated as missing and imputed with the median.
- Imputation, scaling and one-hot encoding live inside a single scikit-learn `Pipeline`, so Flask applies exactly the same transformations as training.
- Three models (Logistic Regression, Random Forest, Gradient Boosting) are compared with 5-fold cross-validated ROC-AUC on the training split. The best is evaluated once on a held-out 20% test set.
- Educational project only, not a medical device.
