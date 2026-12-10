# House Price Predictor: Linear Regression on the California Housing Dataset

**Maincrafts Technology: AI & Machine Learning Internship, Task 1**
Author: Mulakala Ramya Sree Bhavani

Builds and evaluates a **Linear Regression** model that predicts the median house value of a California
neighbourhood. It covers the full ML workflow: data loading, EDA, preprocessing, training, evaluation (MAE, RMSE, R²),
visualization, model saving and a small Streamlit prediction app.

## Project structure

```
.
├── task1_ml_linear_regression.ipynb   # Deliverable 1: the main notebook (code + explanations + plots)
├── Task1_Linear_Regression_Report.pdf # Deliverable 2: 2-4 page report (created by generate_report.py)
├── house_price_model.pkl              # Deliverable 3: saved model (created by the notebook)
├── app.py                             # Deliverable 3: Streamlit prediction app
├── requirements.txt                   # Python libraries
├── README.md                          # This file
│
├── Task1_Complete_Assignment.pdf      # ONE PDF with the whole assignment (setup + report + all code)
├── generate_report.py                 # Builds the PDF from metrics.json + figures/
├── generate_full_pdf.py               # Builds the one-file complete PDF
├── verify_results.py                  # Checks notebook, model and report agree
├── run_all.py                         # Runs everything with one command
│
├── metrics.json                       # (created by the notebook) every result used by the report/app
└── figures/                           # (created by the notebook) all charts as PNG files
```

Files marked "created" appear after you run the notebook. All numbers in the report come from `metrics.json`,
so the report and the notebook always match.

## How to run

### 1. Create and activate a virtual environment
```bash
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1          # (Command Prompt: venv\Scripts\activate.bat)

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install the libraries
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the notebook
Option A (interactive, recommended for learning):
```bash
jupyter notebook
```
Open `task1_ml_linear_regression.ipynb` and choose **Kernel → Restart & Run All**.

Option B (everything automatically: notebook, report, complete one-file PDF and verification):
```bash
python run_all.py
```
> The first run downloads the dataset (needs internet); scikit-learn caches it afterwards.

### 4. Create the PDF report (if you used Option A)
```bash
python generate_report.py
```

If you used Option A, also run `python generate_full_pdf.py` to build `Task1_Complete_Assignment.pdf`.

### 5. Verify that everything is consistent (optional but recommended)
```bash
python verify_results.py
```
It recomputes MAE/RMSE/R² from the saved model, checks that the same numbers appear in the PDF,
checks the report is 2-4 pages and that all files exist.

### 6. Run the Streamlit app
```bash
streamlit run app.py
```
A browser tab opens. Enter the neighbourhood details (the boxes start at the typical/median values), click
**Predict house value**, and the predicted median house value is shown in US dollars.

## Using the saved model in your own code
```python
import joblib, pandas as pd

bundle = joblib.load("house_price_model.pkl")      # dict: model, feature_names, ...
new_house = pd.DataFrame([{
    "MedInc": 5.0, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.0,
    "Population": 1500, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25,
}])[bundle["feature_names"]]
print(bundle["model"].predict(new_house)[0] * 100_000)   # target is in units of $100,000
```

## Notes
* Target `MedHouseVal` is in units of **$100,000** (0.5 = about $50,000).
* `RMSE` is calculated as `np.sqrt(mean_squared_error(...))`. The `squared=False` option used in the starter code
  was removed from newer scikit-learn versions.
* `random_state=42` and `test_size=0.2` are used, as required, so results are reproducible.
* The model is a simple baseline trained on 1990 census data. Do not use it to value real houses.

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment, then `pip install -r requirements.txt` |
| Dataset download fails | Check your internet connection and run the cell again (it is cached after the first success) |
| `python` not found on Windows | Try `py -m venv venv` instead |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, or use Command Prompt |
| `metrics.json not found` | Run the whole notebook first (Step 3) |
| Model loads with a version warning | Re-run the notebook to re-create `house_price_model.pkl` with your installed scikit-learn |
