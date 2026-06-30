# RxInsight AI

Drug Classification Intelligence Platform built with Streamlit, Plotly, Pandas, and scikit-learn.

## Project

RxInsight AI is a healthcare analytics dashboard for classifying drug categories from patient profile features:

- Age
- Sex
- BP
- Cholesterol
- Na_to_K

Prediction target:

- Drug

## Files

- `app.py` - production Streamlit application
- `requirements.txt` - deployment dependencies
- `drug200.csv` - dataset
- `SVMmodel.pkl` - trained sklearn pipeline
- `SVM.ipynb` - model training notebook

## Pages

- Home
- Prediction
- Analytics Dashboard
- Data Insights
- Model Performance
- About Project

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

Upload the following files together:

- `app.py`
- `requirements.txt`
- `drug200.csv`
- `SVMmodel.pkl`
- `SVM.ipynb`

The app loads assets from the project root by default and also supports `data/` and `models/` folders.
