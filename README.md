# Car Price Prediction

Predicts the resale price (in lakhs INR) of a used car or motorcycle with a regression model, from raw CSV to a deployed Streamlit app.

## Files
| File | Purpose |
|---|---|
| `car_price_prediction.ipynb` | Full workflow: EDA, feature engineering, 10-model hyperparameter search, overfitting/underfitting diagnosis and fixes, nested CV, evaluation, saving the model |
| `car_features.py` | Feature engineering shared by the notebook and the app |
| `car_price_model.joblib` | Trained pipeline (ensemble of an RBF SVR and a polynomial ridge regression) plus metadata |
| `app.py` | Streamlit web app |
| `requirements.txt` | Dependencies (scikit-learn pinned to the version used for training) |
| `Dockerfile` | Container deployment |
| `car_data.csv` | Dataset (301 rows) |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py        # opens http://localhost:8501
```

## Deploy options
**Streamlit Community Cloud (free)**
1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io, choose "New app", select the repo, and set the main file to `app.py`.
3. Deploy. You get a public URL.

**Docker**
```bash
docker build -t car-price-app .
docker run -p 8501:8501 car-price-app
```

## Retraining
Open the notebook, run all cells. It overwrites `car_price_model.joblib`; restart the app afterwards.
If you change scikit-learn versions, retrain so the saved model matches.
