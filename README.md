# 🎓 Student Performance Intelligence System
### An AI-Powered Platform for Academic Performance Prediction, Risk Analysis & Personalized Student Interventions

<div align="center">

**Turning Student Data into Actionable Academic Intelligence**

A machine learning-powered decision-support platform that predicts student performance, identifies academic risk factors, and recommends targeted interventions through an interactive dashboard and weighted knowledge graph.

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

</div>

---

## 📌 Overview

The **Student Performance Intelligence System** is an interactive AI-powered academic analytics platform designed to help educators and academic institutions make data-driven decisions.

Instead of simply displaying student grades, the system combines **machine learning, predictive analytics, model explainability, and knowledge graph-based recommendations** to provide a deeper understanding of student performance.

The platform analyzes student attributes, predicts academic outcomes, identifies students who may require additional support, and connects potential risk factors with recommended interventions.

### 🎯 Core Objectives

- **Predict Academic Performance:** Estimate students' final grades using supervised machine learning.
- **Identify Academic Risk:** Classify students into meaningful performance categories.
- **Understand Risk Factors:** Analyze the academic, behavioral, and demographic attributes associated with student outcomes.
- **Recommend Interventions:** Connect identified risk factors with relevant academic support strategies.
- **Support Decision-Making:** Present actionable insights through an interactive analytics dashboard.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 📂 Dataset Management | Upload CSV/XLSX files with schema validation, missing-value analysis, and duplicate detection. |
| 🎯 Risk Classification | Classify students as At-Risk, Average, or Top Performer. |
| 📈 Grade Prediction | Estimate final grades (G3) using regression models. |
| 🤖 Model Comparison | Evaluate multiple classification and regression algorithms. |
| ⚙️ Hyperparameter Tuning | Optimize selected models using GridSearchCV. |
| 📊 Performance Analytics | Explore accuracy, precision, recall, F1-score, MAE, RMSE, and R². |
| 🧠 Knowledge Graph | Visualize relationships between academic risks, root causes, interventions, and outcomes. |
| 👤 Student Intelligence | Analyze individual students and generate personalized recommendations. |
| 📦 Batch Predictions | Analyze multiple students through a single uploaded dataset. |
| 📥 Export & Reporting | Download predictions in CSV/Excel and export graph structures as Neo4j Cypher. |

---

## 🏗️ System Architecture

The application follows a modular machine learning pipeline, transforming raw student records into predictive insights and intervention recommendations.

```text
       STUDENT DATASET
       CSV / XLSX Upload
               |
               ▼
      DATA VALIDATION
   Schema | Missing Values
   Duplicates | Statistics
               |
               ▼
       DATA PROCESSING
   Feature Preparation
   Target Classification
               |
         ┌─────┴─────┐
         ▼           ▼
   CLASSIFICATION  REGRESSION
         |           |
         ▼           ▼
    Risk Level    Final Grade
    Prediction   Prediction
         |           |
         └─────┬─────┘
               ▼
       MODEL EVALUATION
    Metrics | Comparisons
    Feature Importance
               |
               ▼
       KNOWLEDGE GRAPH
    Risk Factors | Causes
    Interventions | Outcomes
               |
               ▼
      STUDENT INTELLIGENCE
   Individual & Batch Analysis
               |
               ▼
       ACTIONABLE INSIGHTS
   Predictions | Recommendations
       CSV / Excel / Cypher
```

---

## 🧠 Machine Learning Models

The system implements two supervised learning tasks.

### 1. Academic Risk Classification

The classification module predicts the academic performance category of each student using the final grade (G3) as the target.

**Performance Categories**

| Final Grade (G3) | Classification |
|---|---|
| G3 < 10 | 🔴 At-Risk |
| 10 ≤ G3 < 15 | 🟡 Average |
| G3 ≥ 15 | 🟢 Top Performer |

**Implemented Algorithms**

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- GridSearchCV-Tuned Random Forest

**Evaluation Metrics**

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Confusion Matrix
- Feature Importance

The final classifier uses a hyperparameter-tuned Random Forest model.

### 2. Final Grade Regression

The regression module estimates a student's final academic grade (G3) based on available student attributes.

**Implemented Algorithms**

- Linear Regression
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- GridSearchCV-Tuned Gradient Boosting Regressor

**Evaluation Metrics**

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Mean squared prediction error |
| RMSE | Prediction error in the original grade scale |
| R² | Proportion of target variance explained by the model |

Cross-validation and model tuning are used to assess and improve model performance.

---

## 🕸️ Knowledge Graph & Recommendation Engine

One of the central components of this project is its **weighted knowledge graph**, which connects student risk categories with potential contributing factors, interventions, and desired academic outcomes.

Rather than presenting a risk prediction in isolation, the graph provides a structured representation of possible academic support pathways.

### Knowledge Graph Structure

```text
             STUDENT
                |
                ▼
          RISK CATEGORY
                |
                ▼
           ROOT CAUSES
          /     |      \
         ▼      ▼       ▼
      Absence  Low     Weak
              Study   Previous
              Time    Grades
         \      |      /
          ▼     ▼     ▼
           INTERVENTIONS
                 |
          ┌──────┼──────┐
          ▼      ▼      ▼
       Tutoring Attendance Study
                 Support  Planning
                 |
                 ▼
          TARGET OUTCOME
          Improved Academic
             Performance
```

### Recommendation Capabilities

The recommendation engine:

1. Identifies a student's predicted academic risk.
2. Examines relevant student attributes and potential root causes.
3. Connects those factors with suitable interventions.
4. Ranks interventions using predefined expert-assigned edge weights.
5. Presents recommendations for individual and batch student analysis.

**Important:** Knowledge graph edge weights are expert-assigned values, not probabilities learned by the machine learning models.

---

## 📊 Dataset

The repository includes a sample dataset:

`student_performance_intelligence/mat2.csv`

The dataset contains **395 student records** and is based on the student performance attributes used throughout the application.

### Dataset Attributes

The system works with demographic, family, behavioral, and academic features, including:

- Student demographic information
- Family and parental background
- Study time and academic support
- Attendance and absences
- Previous academic performance
- Social and behavioral attributes
- Final academic grade (G3)

### Dataset Requirements

| Dataset Type | G3 Required? | Purpose |
|---|---|---|
| Training Dataset | Yes | Train classification and regression models |
| Prediction Dataset | No | Predict outcomes for new students |

The uploaded dataset must contain the supported feature columns defined in `core.py`.

The application validates the uploaded schema before proceeding with analysis.

---

## 🖥️ Application Modules

The Streamlit dashboard provides the following main sections:

### 1. Overview
A centralized view of student performance, predicted academic risk, and key analytical insights.

### 2. Data Management
Upload datasets, validate schemas, inspect missing values, analyze descriptive statistics, and detect duplicate records.

### 3. Models
Explore classification and regression performance, compare algorithms, and inspect evaluation metrics and visualizations.

### 4. Knowledge Graph
Explore the relationships between student risks, potential causes, recommended interventions, and target outcomes.

### 5. Student Intelligence
Generate individual student insights or perform batch predictions, including risk classification and intervention recommendations.

### 6. Export & Reporting
Download prediction results as CSV or Excel and export knowledge graph structures as Neo4j-compatible Cypher.

---

## 🛠️ Technology Stack

| Technology | Role |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web dashboard |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and model evaluation |
| Plotly | Interactive data visualization |
| NetworkX | Knowledge graph construction |
| Joblib | Model persistence |
| OpenPyXL | Excel export |

---

## 📁 Project Structure

```text
Student-Performance-Intelligence-System/
│
├── README.md
│
└── student_performance_intelligence/
    │
    ├── app.py
    │   └── Streamlit dashboard and user interface
    │
    ├── core.py
    │   └── Data validation, model training,
    │       predictions, recommendations,
    │       and knowledge graph logic
    │
    ├── mat2.csv
    │   └── Sample student performance dataset
    │
    ├── models.joblib
    │   └── Saved machine learning model bundle
    │
    ├── requirements.txt
    │   └── Project dependencies
    │
    └── README.md
        └── Application-specific instructions
```

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.10 or newer
- pip package manager
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/satti-112/-Student-Performance-Intelligence-System.git
```

### 2. Navigate to the Project

```bash
cd -Student-Performance-Intelligence-System
```

### 3. Create a Virtual Environment

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r student_performance_intelligence/requirements.txt
```

### 5. Launch the Dashboard

```bash
cd student_performance_intelligence
streamlit run app.py
```

Streamlit will provide a local URL, typically:

```text
http://localhost:8501
```

---

## ⚡ Getting Started

Follow these steps to perform your first analysis:

1. Launch the Streamlit application.
2. Navigate to **Data Management**.
3. Select **Training (needs G3)**.
4. Upload the provided `mat2.csv` dataset.
5. Select **Run Analysis / Train Models**.
6. Explore the Overview dashboard.
7. Navigate to Models to compare algorithm performance.
8. Open Knowledge Graph to inspect risk-factor relationships.
9. Visit Student Intelligence to analyze individual students or perform batch predictions.
10. Export prediction results for further analysis.

For new student predictions, upload a compatible dataset without the `G3` column.

---

## 📌 Important Implementation Notes

- Uploaded training data is maintained within the Streamlit session and is not permanently stored by the application.
- Training updates `models.joblib` with the trained classifier, regressor, and absence threshold.
- Uploading a different dataset clears previous analysis results.
- Knowledge graph edge weights are expert-assigned rather than statistically learned.
- Predictions on students included in the training split may be optimistically biased and should not be interpreted as independent evaluation results.
- Risk classifications represent model-based estimates, not definitive judgments about individual students.

---

## 🔮 Future Improvements

Potential directions for extending the platform include:

- SHAP-based explainable AI for individual predictions.
- Real-time integration with institutional student information systems.
- Automated early-warning notifications for at-risk students.
- More advanced graph-based learning and recommendation techniques.
- Student performance trend analysis across semesters.
- Personalized intervention tracking and outcome evaluation.
- Role-based dashboards for teachers, students, and administrators.
- Deployment through cloud infrastructure.

---

## 🎓 Project Information

**Project:** Student Performance Intelligence System  
**Domain:** Artificial Intelligence | Machine Learning | Educational Data Mining  
**Interface:** Streamlit  
**Core Approach:** Supervised Learning + Weighted Knowledge Graph

Developed as an applied machine learning project exploring how predictive analytics and structured recommendations can support academic decision-making.

---

## 📄 License

No open-source license has currently been specified for this repository. All rights remain with the respective copyright holder unless a license is added.

---

<div align="center">

**Built with Python, Machine Learning & Data Intelligence.**

*Turning academic data into meaningful insights.*

</div>
