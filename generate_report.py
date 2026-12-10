"""
Generates Task1_Linear_Regression_Report.pdf

Every number in the report is read from metrics.json, which is written by the notebook
(task1_ml_linear_regression.ipynb) when it runs. Nothing is typed in by hand, so the report
and the notebook can never disagree.

Usage:   python generate_report.py
"""
import json
import sys
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

BASE = Path(__file__).resolve().parent
METRICS_FILE = BASE / "metrics.json"
FIG_DIR = BASE / "figures"
OUTPUT_PDF = BASE / "Task1_Linear_Regression_Report.pdf"

AUTHOR = "Mulakala Ramya Sree Bhavani"
PRICE_UNIT = 100_000
NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EAF0F7")

REQUIRED_FIGURES = ["feature_distributions.png", "correlation_heatmap.png", "top_feature_relationships.png", "geographic_map.png",
                    "actual_vs_predicted.png", "residual_distribution.png", "residuals_vs_predicted.png"]


def load_inputs():
    if not METRICS_FILE.exists():
        sys.exit("metrics.json not found. Run the notebook first (see README.md, step 3).")
    with open(METRICS_FILE, encoding="utf-8") as f:
        results = json.load(f)
    missing = [name for name in REQUIRED_FIGURES if not (FIG_DIR / name).exists()]
    if missing:
        sys.exit(f"Missing figures: {missing}. Run the whole notebook first.")
    return results


def usd(value):
    return f"${value * PRICE_UNIT:,.0f}"


# ------------------------------------------------------------------------------------ styles
styles = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2,
                      alignment=TA_JUSTIFY, spaceAfter=4)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5, alignment=0)
H1 = ParagraphStyle("H1", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.2, leading=15,
                    textColor=NAVY, spaceBefore=8, spaceAfter=3, keepWithNext=1)
TITLE = ParagraphStyle("Title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=19, leading=23,
                       textColor=colors.white, alignment=0, spaceAfter=0)
SUB = ParagraphStyle("Sub", parent=BODY, textColor=colors.white, fontSize=9.6, alignment=0, spaceAfter=0)
CAPTION = ParagraphStyle("Caption", parent=BODY, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#444444"),
                         alignment=1, spaceAfter=5)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.6, leading=10.8, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("CellB", parent=CELL, fontName="Helvetica-Bold")
CELLH = ParagraphStyle("CellH", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText="\u2022") for t in items]


def image(name, width_cm):
    path = FIG_DIR / name
    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def figure_row(left, right, width_cm, caption_left, caption_right):
    cell_l = [image(left, width_cm), P(caption_left, CAPTION)]
    cell_r = [image(right, width_cm), P(caption_right, CAPTION)]
    table = Table([[cell_l, cell_r]], colWidths=[8.7 * cm, 8.7 * cm])
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return table


def grid_table(rows, col_widths, header=True):
    table = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D2")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
        style += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    table.setStyle(TableStyle(style))
    return table


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "Maincrafts Technology | AI & Machine Learning Internship | Task 1")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ------------------------------------------------------------------------------------ content
def build_story(r):
    story = []
    corr = r["corr_with_target"]
    best_pos = max(corr, key=corr.get)
    worst = min(corr, key=corr.get)
    skewed = [f for f in r["features"] if abs(r["skewness"][f]) > 1]
    fs = r["feature_stats"]
    mean_price = r["target_stats"]["mean"]
    median_price = r["target_stats"]["median"]
    top3 = r["top_features"]

    # --- title banner
    banner = Table([[P("House Price Predictor: Linear Regression on the California Housing Dataset", TITLE)],
                    [P(f"Task 1 Project Report | Prepared by {AUTHOR} | AI &amp; ML Intern, Maincrafts Technology | "
                       f"{date.today():%d %B %Y}", SUB)]], colWidths=[17.4 * cm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                ("TOPPADDING", (0, 0), (0, 0), 9), ("BOTTOMPADDING", (0, -1), (-1, -1), 9)]))
    story += [banner, Spacer(1, 4)]

    # --- 1 Objective
    story += [P("1. Project Title and Objective", H1),
              P("The objective of this project is to build, evaluate and save a <b>Linear Regression</b> model that "
                "predicts the <b>median house value</b> of a neighbourhood in California from eight numerical "
                "features. The project covers the complete machine learning workflow: data loading, exploratory "
                "data analysis (EDA), preprocessing, model training, evaluation, visualization and reporting. "
                "The model is intended as a simple, explainable <i>baseline</i>.")]

    # --- 2 Intro to LR
    story += [P("2. Introduction to Linear Regression", H1),
              P("Linear Regression is a supervised learning algorithm for predicting a continuous number. It "
                "assumes that the target is a weighted sum of the input features: "
                "<i>price = b<sub>0</sub> + b<sub>1</sub>x<sub>1</sub> + b<sub>2</sub>x<sub>2</sub> + ... + "
                "b<sub>8</sub>x<sub>8</sub></i>. Here b<sub>0</sub> is the intercept and each b<sub>i</sub> is the "
                "coefficient (weight) of feature x<sub>i</sub>. During training the algorithm uses <b>Ordinary Least "
                "Squares</b> to choose the weights that minimise the sum of squared differences between actual and "
                "predicted prices on the training data. Once trained, the model is simply these nine numbers, "
                "which makes it fast and easy to interpret.")]

    # --- 3 Dataset
    story += [P("3. Dataset Description", H1),
              P(f"The California Housing dataset (loaded with <font face='Courier'>sklearn.datasets."
                f"fetch_california_housing</font>) is based on the 1990 US census. It contains <b>{r['n_rows']:,} "
                f"rows</b>, each describing one census block group, with <b>{len(r['features'])} input "
                f"features</b> and one target, <b>MedHouseVal</b>, measured in units of $100,000.")]
    desc = [("MedInc", "Median household income (tens of thousands of USD)"),
            ("HouseAge", "Median age of houses (years)"),
            ("AveRooms", "Average rooms per household"),
            ("AveBedrms", "Average bedrooms per household"),
            ("Population", "People living in the block group"),
            ("AveOccup", "Average people per household"),
            ("Latitude / Longitude", "Geographic location of the block group"),
            ("MedHouseVal (target)", "Median house value in $100,000s")]
    rows = [[P("Column", CELLH), P("Meaning", CELLH)]] + [[P(a, CELLB), P(b, CELL)] for a, b in desc]
    story += [grid_table(rows, [4.3 * cm, 13.1 * cm])]

    # --- 4 EDA
    eda = [f"<b>Data quality:</b> {r['total_missing']} missing values and {r['duplicate_rows']} duplicate rows were "
           f"found" + (", so the data needed no cleaning." if r['total_missing'] == 0 and r['duplicate_rows'] == 0
                       else ", and these were reviewed before modelling."),
           f"<b>Target:</b> the median house value ranges from {usd(r['target_stats']['min'])} to "
           f"{usd(r['target_stats']['max'])}, with a mean of {usd(mean_price)} and a median of {usd(median_price)}."]
    if r["target_pct_at_max"] > 1:
        eda.append(f"<b>Capped target:</b> {r['target_pct_at_max']:.1f}% of the rows ({r['target_count_at_max']:,}) "
                   f"share exactly the maximum value ({usd(r['target_stats']['max'])}), which suggests that the "
                   f"target was capped and that very expensive areas are under-represented.")
    eda.append(f"<b>Strongest relationships:</b> <i>{best_pos}</i> has the strongest positive correlation with house "
               f"value ({corr[best_pos]:+.2f}). The three features most strongly related to price (positive or "
               f"negative) are {', '.join(f'<i>{t}</i> ({corr[t]:+.2f})' for t in top3)}. "
               f"The weakest/most negative correlation is <i>{worst}</i> ({corr[worst]:+.2f}).")
    if skewed:
        ex = skewed[0]
        eda.append(f"<b>Skewed features and outliers:</b> {', '.join(skewed)} are strongly right-skewed. For example, "
                   f"<i>{ex}</i> has a median of {fs[ex]['median']:.2f} but a maximum of {fs[ex]['max']:,.1f}, "
                   f"which points to extreme values (outliers).")
    story += [P("4. Exploratory Data Analysis Findings", H1)] + bullets(eda)
    story += [Spacer(1, 3), image("feature_distributions.png", 13.4),
              P("Figure 1: Histograms of all features and the target. Skewed features have a long tail to the right.",
                CAPTION)]
    story += [figure_row("correlation_heatmap.png", "geographic_map.png", 8.3,
                         "Figure 2: Correlation heatmap of features and target.",
                         "Figure 3: House values by location (latitude and longitude)."),
              image("top_feature_relationships.png", 15.5),
              P("Figure 4: The three features most strongly correlated with house value, with best-fit lines.",
                CAPTION)]

    # --- 5 Preprocessing
    story += [P("5. Data Preprocessing Steps", H1)] + bullets([
        "<b>Features and target:</b> X holds the eight input columns; y holds MedHouseVal.",
        f"<b>Train/test split:</b> <font face='Courier'>train_test_split(test_size=0.2, random_state=42)</font> "
        f"gave {r['n_train']:,} training rows (80%) and {r['n_test']:,} test rows (20%). The fixed random state "
        f"makes the results reproducible.",
        "<b>Cleaning, encoding, scaling:</b> no imputation or encoding was required because all columns are numeric "
        "and complete. Feature scaling is not needed for ordinary Linear Regression: a model trained on "
        "standardized features "
        + ("gave different predictions" if r["scaling_changes_predictions"] else "produced identical predictions")
        + " in the notebook check. Standardization was therefore used only to compare coefficient sizes fairly. "
          "Outliers were kept because they are genuine neighbourhoods and the aim was a baseline."])

    # --- 6 Training
    story += [P("6. Model Training Methodology", H1),
              P("A <font face='Courier'>LinearRegression()</font> model from scikit-learn was created and fitted on "
                "the training set with <font face='Courier'>model.fit(X_train, y_train)</font>. Predictions for the "
                "unseen test set were generated with <font face='Courier'>model.predict(X_test)</font>. The fitted "
                f"model has an intercept of {r['intercept']:.3f} and eight coefficients. Training and test scores "
                f"were compared and a 5-fold cross-validation was run on the training data to check for "
                f"overfitting. The trained model was saved with joblib as <font face='Courier'>"
                f"house_price_model.pkl</font>.")]

    # --- 7 Metrics
    metric_rows = [
        [P("Metric", CELLH), P("Test set", CELLH), P("Training set", CELLH), P("Meaning", CELLH)],
        [P("MAE", CELLB), P(f"{r['mae']:.4f}", CELL), P(f"{r['train_mae']:.4f}", CELL),
         P(f"Average absolute error (about {usd(r['mae'])} on the test set)", CELL)],
        [P("RMSE", CELLB), P(f"{r['rmse']:.4f}", CELL), P(f"{r['train_rmse']:.4f}", CELL),
         P(f"Root of average squared error; penalises large mistakes (about {usd(r['rmse'])})", CELL)],
        [P("R<super>2</super>", CELLB), P(f"{r['r2']:.4f}", CELL), P(f"{r['train_r2']:.4f}", CELL),
         P("Share of variation in house value explained by the model", CELL)],
        [P("CV R<super>2</super> (5-fold)", CELLB), P("-", CELL),
         P(f"{r['cv_r2_mean']:.4f} (std {r['cv_r2_std']:.4f})", CELL),
         P("Average R<super>2</super> across 5 folds of the training data", CELL)]]
    story += [KeepTogether([P("7. Evaluation Metrics (Actual Results)", H1),
                            P("The metrics below were calculated by the notebook on the held-out test set. "
                              "Target values are in units of $100,000.", BODY),
                            grid_table(metric_rows, [3.1 * cm, 2.3 * cm, 3.6 * cm, 8.4 * cm])])]

    # --- 8 Visualizations
    story += [P("8. Important Visualizations", H1),
              figure_row("actual_vs_predicted.png", "residual_distribution.png", 8.3,
                         "Figure 5: Actual vs predicted prices. Points on the red line are perfect predictions.",
                         "Figure 6: Distribution of residuals (actual minus predicted)."),
              KeepTogether([image("residuals_vs_predicted.png", 9.2),
                            P("Figure 7: Residuals vs predicted values. A random band around zero would be ideal.",
                              CAPTION)])]

    # --- 9 Interpretation
    strength = "strong" if r["r2"] >= 0.7 else "moderate" if r["r2"] >= 0.5 else "weak"
    interp = [f"<b>MAE:</b> the typical prediction is off by about {usd(r['mae'])}, roughly "
              f"{r['mae'] / r['target_stats']['mean']:.0%} of the average house value ({usd(mean_price)}).",
              f"<b>RMSE:</b> {r['rmse']:.3f} is {r['rmse'] / r['mae']:.2f} times the MAE, so some predictions have "
              f"larger errors than the typical one.",
              f"<b>R<super>2</super>:</b> the model explains about {r['r2']:.0%} of the variation in house values "
              f"({strength} fit). Training R<super>2</super> ({r['train_r2']:.3f}) and test R<super>2</super> "
              f"({r['r2']:.3f}) are "
              + ("close, so there is no sign of overfitting." if abs(r['train_r2'] - r['r2']) < 0.05
                 else "noticeably different, which may indicate overfitting."),
              f"<b>Residuals:</b> the mean residual is {r['resid_mean']:+.3f} (close to zero means no overall bias) "
              f"with a standard deviation of {r['resid_std']:.3f}."]
    if r.get("resid_mean_high_value") is not None:
        side = "under-predicts" if r["resid_mean_high_value"] > 0 else "over-predicts"
        interp.append(f"For the {r['n_high_value_test']} most expensive test areas (actual value 4.5 or more) the mean "
                      f"residual is {r['resid_mean_high_value']:+.3f}, so the model on average {side} there.")
    if r["n_negative_predictions"] > 0:
        interp.append(f"The model predicted a negative price for {r['n_negative_predictions']} test area(s), which "
                      f"is impossible in reality and shows a limit of a plain linear model.")
    story += [P("9. Model Performance Interpretation", H1)] + bullets(interp)

    # --- 10 Limitations
    story += [P("10. Limitations and Possible Improvements", H1),
              P("<b>Limitations:</b>")] + bullets([
        "A straight-line model cannot capture non-linear effects such as the strong influence of location.",
        "The capped target and outliers limit how well very expensive or unusual areas are predicted.",
        "Correlated features (e.g. AveRooms and AveBedrms) make individual coefficients hard to interpret.",
        "The data is from the 1990 census, so predictions must not be used to value real houses today."]) + [
              P("<b>Possible improvements:</b>")] + bullets([
        "Feature engineering (rooms per person, distance to coast or cities) and outlier handling.",
        "Regularised models (Ridge, Lasso) and polynomial or interaction features.",
        "Non-linear models such as Random Forest or Gradient Boosting, with cross-validation and tuning."])

    # --- 11 Conclusion
    story += [P("11. Conclusion", H1),
              P(f"A Linear Regression baseline was trained on {r['n_train']:,} block groups and evaluated on "
                f"{r['n_test']:,} unseen block groups, giving MAE = {r['mae']:.4f}, RMSE = {r['rmse']:.4f} and "
                f"R<super>2</super> = {r['r2']:.4f}. The model is simple, fast and explainable, and it provides a "
                f"clear benchmark for more advanced models. The project also delivered a saved model and a Streamlit "
                f"app for predictions on new inputs. The notebook, this report and the saved metrics file "
                f"(metrics.json) all use the same numbers.")]
    return story


def main():
    results = load_inputs()
    doc = SimpleDocTemplate(str(OUTPUT_PDF), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.7 * cm,
                            title="Task 1: House Price Predictor (Linear Regression) - Report", author=AUTHOR)
    doc.build(build_story(results), onFirstPage=on_page, onLaterPages=on_page)
    print(f"Report written: {OUTPUT_PDF.name}")


if __name__ == "__main__":
    main()
