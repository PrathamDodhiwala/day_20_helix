# HELIX — Explainable AI & Model Decision Lab (Day 20)

A visually designed Streamlit machine-learning research studio featuring a real Random Forest classifier, reproducible synthetic data, held-out test evaluation, permutation feature importance, interactive what-if prediction controls, model-response curves, ROC analysis, confusion matrix and exports.

## Run (Windows / Python 3.10)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will attempt to open the local URL automatically. If it does not, visit http://localhost:8501.

## Workspaces

1. Intelligence Overview — model metrics, global feature influence, prediction mix.
2. Prediction Playground — change eight inputs and inspect predicted probability.
3. Explainability Studio — permutation importance and one-feature model response.
4. Model Diagnostics — confusion matrix, ROC, classification report.
5. Data & Export — inspect and download synthetic dataset, test predictions, importance and JSON metrics.

## Methodology and limitations

- Data is **synthetic** from `sklearn.datasets.make_classification`, seed 42. No API keys, no external datasets.
- Random Forest trained on a stratified 73% training / 27% held-out test split.
- Permutation importance is calculated on the held-out test set using accuracy scoring. It is a global measure, **not SHAP** or a causal attribution.
- What-if comparisons and response curves show model sensitivity to input changes; they do not prove real-world causal effects.
- The same held-out test set is used for reporting metrics and computing permutation importance; this is a demonstration, not an independently validated deployment.
- The dark UI is implemented with custom HTML/CSS plus Plotly dark chart themes. Appearance can vary by Streamlit version/browser.
