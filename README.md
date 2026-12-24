# Student Performance Intelligence System
<div align="center">
**An interactive AI dashboard that predicts student outcomes, explains risk factors, and recommends targeted interventions.**
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey)](#license)
</div>
## Overview
The **Student Performance Intelligence System** turns student data into an actionable decision-support dashboard. It combines supervised machine learning with a weighted knowledge graph to help educators understand:
- Which students may need support
- What factors contribute to academic risk
- How well a student is likely to perform in the final grade
- Which interventions are the strongest match
The project includes a ready-to-use sample dataset and a trained model artifact.
## Features
| Area | What it provides |
|---|---|
| **Dataset management** | CSV/XLSX uploads, schema validation, missing-value checks, statistics, and duplicate detection |
| **Risk classification** | Predicts **At-Risk**, **Average**, or **Top Performer** using G3-based class boundaries |
| **Final-grade regression** | Estimates G3 using cross-validation and tuned regression models |
| **Model intelligence** | Accuracy, macro precision/recall/F1, confusion matrix, residual plots, and feature importance |
| **Knowledge graph** | Visualizes risk, root causes, interventions, and target outcomes |
| **Student recommendations** | Highlights root causes and ranks interventions for individual or batch predictions |
| **Export** | Downloads predictions as CSV or Excel and the graph as Neo4j Cypher |
## How It Works
1. Upload a training dataset containing the supported student attributes and `G3`.
2. The app validates the data and creates three risk classes:
   - `G3 < 10` → **At-Risk**
   - `10 <= G3 < 15` → **Average**
   - `G3 >= 15` → **Top Performer**
3. Classification and regression models are trained and evaluated.
4. A knowledge graph connects risk levels to root causes, interventions, and goals.
5. Users can inspect a student or upload a new dataset without G3 for predictions.
## Models
### Classification
- Logistic Regression
- Decision Tree
- Random Forest
- GridSearch-tuned Random Forest for the final classifier
### Regression
- Linear Regression
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- GridSearch-tuned Gradient Boosting Regressor
The application reports held-out test accuracy and final-grade metrics including MAE, MSE, RMSE, and R².
## Dataset
`student_performance_intelligence/mat2.csv` is a 395-row sample dataset based on the student attributes used throughout the app.
The model expects the standard numeric and categorical fields defined in `core.py`, including demographic, family, behavioral, and academic attributes. `G3` is required only when training. Uploading a dataset without `G3` enables prediction for new students.
## Quick Start
### Requirements
- Python 3.10 or newer
- `pip`
### Installation
```bash
git clone https://github.com/satti-112/-Student-Performance-Intelligence-System.git
cd -Student-Performance-Intelligence-System
python -m venv .venv
source .venv/bin/activate
pip install -r student_performance_intelligence/requirements.txt
```
For Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r student_performance_intelligence/requirements.txt
```
### Run the Dashboard
```bash
cd student_performance_intelligence
streamlit run app.py
```
Open the local URL shown by Streamlit, then:
1. Go to **Data Management**
2. Select **Training (needs G3)**
3. Upload `mat2.csv` or another compatible dataset
4. Select **Run Analysis / Train Models**
5. Explore the **Overview**, **Models**, **Knowledge Graph**, and **Student Intelligence** pages
## Project Structure
```text
.
├── README.md
└── student_performance_intelligence/
    ├── app.py                  # Streamlit dashboard
    ├── core.py                 # Validation, training, recommendations, and graph logic
    ├── mat2.csv                # Sample student dataset
    ├── models.joblib           # Saved model bundle
    ├── requirements.txt        # Python dependencies
    └── README.md               # Application run notes
```
## Technology Stack
- **Streamlit** for the interactive web interface
- **Pandas** and **NumPy** for data processing
- **scikit-learn** for classification, regression, tuning, and evaluation
- **Plotly** for charts and graph visualization
- **NetworkX** for knowledge graph construction
- **Joblib** for model persistence
- **OpenPyXL** for Excel export
## Data and Output Notes
- Uploaded training data is held in the Streamlit session and is not stored permanently by the app.
- Training rewrites `models.joblib` with the trained classifier, regressor, and absence threshold.
- Knowledge graph edge weights are expert-assigned values, not learned probabilities.
- Prediction for a student included in the training split is flagged as potentially optimistic.
## License
No license is currently specified for this repository.
‎copilot-worktrees/Student-Performance-Intelligence-System/student_performance_intelligence/README.md‎
+21
-8
Lines changed: 21 additions & 8 deletions
Original file line number	Diff line number	Diff line change
# Student Performance Intelligence System
## Run on Windows
    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
Then: Data Management → upload `mat2.csv` → Run Analysis.
`core.py` holds the notebook logic; `app.py` is the interface.
Training also writes `models.joblib`. Uploading a different dataset clears old results.
The complete project overview, features, setup instructions, and model details are available in the [main README](../README.md).
## Run the App
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
On Windows PowerShell:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Then open **Data Management**, upload `mat2.csv`, and select **Run Analysis / Train Models**.
