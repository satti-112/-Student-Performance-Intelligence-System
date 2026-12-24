"""Logic ported from Code_Ai_Final.ipynb."""
import time, numpy as np, pandas as pd, networkx as nx
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import *

NUM = "age Medu Fedu traveltime studytime failures famrel freetime goout Dalc Walc health absences G1 G2 G3".split()
CAT = "school sex address famsize Pstatus Mjob Fjob reason guardian schoolsup famsup paid activities nursery higher internet romantic".split()
BASE = ["studytime", "failures", "absences", "G1", "G2"]
LABELS = ["At-Risk", "Average", "Top Performer"]

def load(file):
    if file.name.lower().endswith("xlsx"):
        df = pd.read_excel(file)
    else:
        df = pd.read_csv(file, sep=None, engine="python")
    return df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed") or c == ""])

def validate(df, training):
    need = [c for c in NUM + CAT if training or c != "G3"]
    errors = [f"Missing column: {c}" for c in need if c not in df]
    for c in [c for c in need if c in df]:
        if df[c].isna().any():
            errors.append(f"{c}: {df[c].isna().sum()} missing values")
        if c in NUM:
            v = pd.to_numeric(df[c], errors="coerce")
            if (v.isna() & df[c].notna()).any():
                errors.append(f"{c}: non-numeric values")
            elif c in ("G1", "G2", "G3") and ((v < 0) | (v > 20)).any():
                errors.append(f"{c}: grades must be 0-20")
    if training and "G3" in df and not errors:
        n = df.G3.apply(risk_of).value_counts()
        if len(n) < 3 or n.min() < 7 or len(df) < 50:
            errors.append("Need 50+ rows and at least 7 students in each risk class")
    extra = [c for c in df if c not in NUM + CAT]
    return errors, extra

def risk_of(g):
    return "At-Risk" if g < 10 else "Average" if g < 15 else "Top Performer"

def prep(X):
    return ColumnTransformer([
        ("num", StandardScaler(), X.select_dtypes("number").columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), X.select_dtypes(exclude="number").columns)])

def reg_metrics(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": mse ** .5, "R²": r2_score(y, p)}

def train(df, progress=lambda f, t: None):
    X, yr = df[[c for c in df if c in NUM + CAT and c != "G3"]], df.G3
    yc = yr.apply(risk_of)
    Xtr, Xte, ctr, cte, rtr, rte = train_test_split(X, yc, yr, test_size=.2, random_state=42, stratify=yc)
    R = dict(X_test=Xte, yc_test=cte, yr_test=rte)

    progress(.1, "Cross-validating classifiers")
    rows = []
    for name, m in {"Logistic Regression": LogisticRegression(max_iter=2000),
                    "Decision Tree": DecisionTreeClassifier(random_state=42),
                    "Random Forest": RandomForestClassifier(random_state=42)}.items():
        s = cross_val_score(Pipeline([("prep", prep(Xtr)), ("model", m)]), Xtr, ctr, cv=5, scoring="accuracy")
        rows.append({"Model": name, "CV accuracy": s.mean(), "Std": s.std()})
    R["clf_cv"] = pd.DataFrame(rows)

    progress(.3, "Tuning Random Forest")
    t = time.time()
    g = GridSearchCV(Pipeline([("prep", prep(Xtr)), ("model", RandomForestClassifier(random_state=42))]),
                     {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 5, 10],
                      "model__min_samples_split": [2, 5]}, cv=5, scoring="f1_macro").fit(Xtr, ctr)
    R.update(clf=g.best_estimator_, clf_params=g.best_params_, clf_time=time.time() - t)
    pred = R["clf"].predict(Xte)
    R["clf_report"] = pd.DataFrame(classification_report(cte, pred, labels=LABELS, output_dict=True, zero_division=0)).T
    R["clf_acc"] = accuracy_score(cte, pred)
    R["cm"] = confusion_matrix(cte, pred, labels=LABELS)
    ng = Xtr.drop(columns=["G1", "G2"])
    m = Pipeline([("prep", prep(ng)), ("model", RandomForestClassifier(n_estimators=200, random_state=42))]).fit(ng, ctr)
    R["clf_acc_ng"] = accuracy_score(cte, m.predict(Xte[ng.columns]))
    R["importance"] = pd.Series(R["clf"][-1].feature_importances_,
                                index=R["clf"][0].get_feature_names_out()).nlargest(10)

    progress(.6, "Training regression models")
    def scaled(m): return Pipeline([("scale", StandardScaler()), ("model", m)])
    rows = []
    for name, m in {"Linear Regression": LinearRegression(), "Ridge": Ridge(),
                    "Random Forest": RandomForestRegressor(random_state=42),
                    "Gradient Boosting": GradientBoostingRegressor(random_state=42)}.items():
        s = -cross_val_score(scaled(m), Xtr[BASE], rtr, cv=5, scoring="neg_root_mean_squared_error")
        rows.append({"Model": name, "CV RMSE": s.mean()})
    R["reg_cv"] = pd.DataFrame(rows)
    t = time.time()
    g = GridSearchCV(scaled(GradientBoostingRegressor(random_state=42)),
                     {"model__n_estimators": [100, 200], "model__learning_rate": [.03, .1],
                      "model__max_depth": [2, 3]}, cv=5, scoring="neg_root_mean_squared_error").fit(Xtr[BASE], rtr)
    R.update(reg=g.best_estimator_, reg_params=g.best_params_, reg_time=time.time() - t)
    R["reg_pred"] = R["reg"].predict(Xte[BASE])
    R["reg_metrics"] = reg_metrics(rte, R["reg_pred"])

    progress(.85, "Feature selection experiments")
    for key, cols in (("select_all", list(X)), ("select_ng", list(ng))):
        g = GridSearchCV(Pipeline([("prep", prep(Xtr[cols])), ("select", SelectKBest(f_regression)), ("model", Ridge())]),
                         {"select__k": [5, 10, 15, "all"], "model__alpha": [.1, 1, 10]},
                         cv=5, scoring="neg_root_mean_squared_error").fit(Xtr[cols], rtr)
        R[key] = reg_metrics(rte, g.predict(Xte[cols]))
    R["abs_limit"] = int(np.ceil(Xtr.absences.quantile(.75)))
    R["G"] = build_graph()
    return R

LAYERS = {"Risk_Level": LABELS,
          "Root_Cause": ["High_Absences", "Low_StudyTime", "Past_Failures", "Low_Prior_Grades"],
          "Intervention": ["Tutoring", "Counseling", "Study_Group"],
          "Target_Goal": ["Improve_Attendance", "Improve_Grades", "Pass_the_Course", "Maintain_Excellence"]}

def build_graph():
    G = nx.DiGraph()
    for layer, nodes in LAYERS.items():
        G.add_nodes_from(nodes, layer=layer)
    A, L, P, W = LAYERS["Root_Cause"]
    for risk, ws in (("At-Risk", (.8, .7, .9, .9)), ("Average", (.4, .5, .4, .5))):
        for c, w in zip((A, L, P, W), ws):
            G.add_edge(risk, c, relation="caused_by", weight=w)
    for rel, text in (("treated_by", f"{A} Counseling .9,{A} Study_Group .4,{L} Study_Group .8,{L} Tutoring .5,"
                       f"{P} Tutoring .9,{P} Counseling .5,{W} Tutoring .9,{W} Study_Group .5"),
                      ("achieves", "Tutoring Pass_the_Course .9,Tutoring Improve_Grades .8,Counseling Improve_Attendance .9,"
                       "Counseling Pass_the_Course .6,Study_Group Improve_Grades .8,Study_Group Maintain_Excellence .7")):
        for e in text.split(","):
            u, v, w = e.split()
            G.add_edge(u, v, relation=rel, weight=float(w))
    for u, v in zip(LABELS, ["Pass_the_Course", "Improve_Grades", "Maintain_Excellence"]):
        G.add_edge(u, v, relation="aims_for", weight=1.0)
    return G

def recommend(R, row):
    """row: one-row DataFrame."""
    G, s = R["G"], row.iloc[0]
    X = row[R["X_test"].columns]
    risk = R["clf"].predict(X)[0]
    proba = dict(zip(R["clf"].classes_, R["clf"].predict_proba(X)[0]))
    g3 = R["reg"].predict(row[BASE])[0]
    found = {"High_Absences": s.absences >= R["abs_limit"], "Low_StudyTime": s.studytime == 1,
             "Past_Failures": s.failures >= 1, "Low_Prior_Grades": (s.G1 + s.G2) / 2 < 10}
    causes = [c for c, yes in found.items() if yes and G.has_edge(risk, c)]
    scores, paths = {}, []
    goals = [g for g in G[risk] if G[risk][g]["relation"] == "aims_for"]
    for c in causes:
        for i in G[c]:
            scores[i] = scores.get(i, 0) + G[c][i]["weight"]
            paths.append((i, [risk, c, i]))
    if not causes:
        for goal in goals:
            for i in G.predecessors(goal):
                if G.nodes[i]["layer"] == "Intervention":
                    scores[i] = scores.get(i, 0) + G[i][goal]["weight"]
                    paths.append((i, [risk, goal, i]))
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return dict(risk=risk, proba=proba, g3=g3, causes=causes, ranked=ranked, goals=goals, paths=paths)

def cypher(G):
    out = [f"MERGE (:{d['layer']} {{name: '{n}'}});" for n, d in G.nodes(data=True)]
    out += [f"MATCH (a {{name:'{u}'}}), (b {{name:'{v}'}}) MERGE (a)-[:{d['relation'].upper()} {{weight:{d['weight']}}}]->(b);"
            for u, v, d in G.edges(data=True)]
    return "\n".join(out)
