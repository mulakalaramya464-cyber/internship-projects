"""
One-command runner:  python run_all.py

1. Executes the notebook top to bottom (creates figures/, house_price_model.pkl, metrics.json)
2. Builds Task1_Linear_Regression_Report.pdf from the real results
3. Verifies that notebook, saved model and report agree
"""
import subprocess
import sys

NOTEBOOK = "task1_ml_linear_regression.ipynb"

steps = [
    ("Running the notebook (downloads the dataset the first time)",
     [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
      "--ExecutePreprocessor.timeout=900", NOTEBOOK]),
    ("Generating the PDF report", [sys.executable, "generate_report.py"]),
    ("Building the complete one-file PDF", [sys.executable, "generate_full_pdf.py"]),
    ("Verifying consistency", [sys.executable, "verify_results.py"]),
]

for title, command in steps:
    print(f"\n=== {title} ===")
    if subprocess.run(command).returncode != 0:
        sys.exit(f"Step failed: {title}. Read the error above (see Troubleshooting in README.md).")

print("\nAll done. Deliverables are in this folder.")
