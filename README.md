# BMW Price Intelligence

A modern Streamlit application that predicts BMW vehicle prices using a trained XGBoost Regressor.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Project files

- `app.py` — Streamlit dashboard and prediction preprocessing
- `xgboost_best_model.pkl` — trained XGBoost model
- `bmw_cars_market_dataset_synthetic.csv` — source dataset
- `BMW Price Predictions.ipynb` — model development notebook
