import io, joblib, networkx as nx, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from core import *

st.set_page_config("Student Performance Intelligence System", "🎓", layout="wide")
st.markdown("<style>[data-testid=stMetric]{border:1px solid #2b3a67;border-radius:14px;padding:14px}</style>", unsafe_allow_html=True)
S = st.session_state
page = st.sidebar.radio("Navigate", ["Overview", "Data Management", "Models", "Knowledge Graph", "Student Intelligence"])
st.title("Student Performance Intelligence System")
st.caption(f"Dataset: {S.get('name', 'none')} · Models: {'trained at ' + S['at'] if 'R' in S else 'not trained'}")
df, R = S.get("df"), S.get("R")

def cards(d):
    for col, (k, v) in zip(st.columns(len(d)), d.items()):
        col.metric(k, v)

def graph_fig(G, path=()):
    pos = {n: (x, -i + len(ns) / 2) for x, ns in enumerate(LAYERS.values()) for i, n in enumerate(ns)}
    on = set(zip(path, path[1:]))
    fig = go.Figure()
    for u, v, d in G.edges(data=True):
        (a, b), (c, e) = pos[u], pos[v]
        hot = (u, v) in on or (v, u) in on
        fig.add_annotation(x=c, y=e, ax=a, ay=b, xref="x", yref="y", axref="x", ayref="y", text="",
                           arrowhead=2, standoff=14, arrowcolor="#22d3ee" if hot else "#64748b",
                           arrowwidth=4 if hot else 1, hovertext=f"{d['relation']} {d['weight']}")
        fig.add_trace(go.Scatter(x=[a + (c - a) * .65], y=[b + (e - b) * .65], mode="markers", marker=dict(size=7, color="#64748b"),
                                 hovertext=f"{u} → {v}: {d['relation']} ({d['weight']})", hoverinfo="text"))
    for (layer, ns), color in zip(LAYERS.items(), ["#f43f5e", "#a855f7", "#3b82f6", "#10b981"]):
        ns = [n for n in ns if n in G]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], text=ns, name=layer,
                                 mode="markers+text", textposition="bottom center", marker=dict(size=28, color=color)))
    fig.update_layout(height=600, xaxis=dict(visible=False, range=[-.3, 3.3]), yaxis_visible=False)
    return fig

if page == "Data Management":
    mode = st.radio("Workflow", ["Training (needs G3)", "New students (no G3)"], horizontal=True)
    training = mode.startswith("Training")
    f = st.file_uploader("CSV or XLSX", ["csv", "xlsx"])
    if f:
        try:
            d = load(f)
        except Exception as e:
            st.error(f"Could not read file: {e}"); st.stop()
        errors, extra = validate(d, training)
        cards({"Rows": len(d), "Columns": d.shape[1], "Missing": int(d.isna().sum().sum()), "Duplicates": int(d.duplicated().sum())})
        st.dataframe(d)
        st.dataframe(pd.DataFrame({"type": d.dtypes.astype(str), "missing": d.isna().sum(), "unique": d.nunique()}))
        st.dataframe(d.describe())
        if extra: st.warning(f"Unexpected columns (ignored by models): {extra}")
        if errors: st.error("Cannot proceed:\n\n- " + "\n- ".join(errors))
        elif not training:
            S["new"] = d
            st.success("Saved. Open Student Intelligence.")
        else:
            if f.file_id != S.get("fid"):
                S.pop("R", None)
                S.update(df=d, name=f.name, fid=f.file_id)
            if st.button("Run Analysis / Train Models", type="primary"):
                bar = st.progress(0.0)
                S["R"] = train(d, lambda v, t: bar.progress(v, t))
                S["at"] = pd.Timestamp.now().strftime("%d %b %H:%M")
                joblib.dump({k: S["R"][k] for k in ("clf", "reg", "abs_limit")}, "models.joblib")
                bar.progress(1.0, "Done")
                st.rerun()
elif R is None:
    st.info("Upload a training dataset in Data Management and click Run Analysis.")
elif page == "Overview":
    risk = df.G3.apply(risk_of)
    st.subheader("Dataset statistics")
    cards({"Students": len(df), **{k: int((risk == k).sum()) for k in LABELS}, "Avg G3": f"{df.G3.mean():.2f}"})
    st.subheader("Model evaluation (held-out test set)")
    cards({"Accuracy": f"{R['clf_acc']:.3f}", "R²": f"{R['reg_metrics']['R²']:.3f}", "RMSE": f"{R['reg_metrics']['RMSE']:.3f}"})
    a, b = st.columns(2)
    a.plotly_chart(px.pie(names=risk, hole=.55, title="Risk distribution"))
    b.plotly_chart(px.histogram(df, x="G3", title="Final grades"))
    col = st.selectbox("Explore against G3", [c for c in df if c != "G3"], index=list(df.drop(columns="G3")).index("G2"))
    st.plotly_chart(px.scatter(df, x=col, y="G3", color=risk))
    st.plotly_chart(px.imshow(df.corr(numeric_only=True), title="Correlation", height=600))
    st.write(f"- {(risk == 'At-Risk').mean():.1%} of students are At-Risk.\n"
             f"- Mean G3 with past failures: {df[df.failures > 0].G3.mean():.2f}; without: {df[df.failures == 0].G3.mean():.2f}.\n"
             f"- Top classifier feature: {R['importance'].index[0]}.")
elif page == "Models":
    a, b = st.tabs(["Classification", "Regression"])
    with a:
        macro = R["clf_report"].loc["macro avg"]
        cards({"Test accuracy": f"{R['clf_acc']:.3f}", "Macro precision": f"{macro.precision:.3f}", "Macro recall": f"{macro.recall:.3f}",
               "Macro F1": f"{macro['f1-score']:.3f}", "Without G1/G2": f"{R['clf_acc_ng']:.3f}"})
        st.caption("G1 and G2 are earlier period grades of the same course, so they carry much of the information about G3.")
        st.dataframe(R["clf_cv"]); st.write(R["clf_params"], f"Tuning time {R['clf_time']:.1f}s")
        st.plotly_chart(px.imshow(R["cm"], x=LABELS, y=LABELS, text_auto=True, labels=dict(x="Predicted", y="Actual")))
        st.dataframe(R["clf_report"])
        st.plotly_chart(px.bar(R["importance"][::-1], orientation="h", title="Top 10 features"))
    with b:
        cards({k: f"{v:.3f}" for k, v in R["reg_metrics"].items()})
        st.dataframe(R["reg_cv"]); st.write(R["reg_params"], f"Tuning time {R['reg_time']:.1f}s")
        y, p = R["yr_test"], R["reg_pred"]
        st.plotly_chart(px.scatter(x=y, y=p, labels=dict(x="Actual", y="Predicted")).add_shape(type="line", x0=0, y0=0, x1=20, y1=20))
        st.plotly_chart(px.scatter(x=p, y=y - p, labels=dict(x="Predicted", y="Residual")))
        st.write("Feature selection (all features)", R["select_all"], "Without G1/G2", R["select_ng"])
elif page == "Knowledge Graph":
    G = R["G"]
    st.caption("Edge weights are expert-assigned, not learned probabilities.")
    keep = st.multiselect("Layers", list(LAYERS), list(LAYERS))
    rels = st.multiselect("Relations", ["caused_by", "treated_by", "achieves", "aims_for"], ["caused_by", "treated_by", "achieves", "aims_for"])
    node = st.selectbox("Highlight node", ["None", *G])
    H = nx.DiGraph([(u, v, d) for u, v, d in G.edges(data=True) if d["relation"] in rels and G.nodes[u]["layer"] in keep and G.nodes[v]["layer"] in keep])
    H.add_nodes_from(n for n in G if G.nodes[n]["layer"] in keep)
    fig = graph_fig(H)
    if node in H:
        near = {node, *H.successors(node), *H.predecessors(node)}
        for a in fig.layout.annotations: a.opacity = .25
        for t in fig.data:
            if t.text: t.marker.opacity = [1 if n in near else .25 for n in t.text]
    st.plotly_chart(fig)
    st.write("**At-Risk intervention paths**", [" → ".join(p) for p in nx.all_simple_paths(G, "At-Risk", "Pass_the_Course") if len(p) == 4])
    st.write("**Treatments for Past_Failures**", sorted(G["Past_Failures"], key=lambda i: -G["Past_Failures"][i]["weight"]))
    st.write("**Everything leading to Improve_Attendance**", sorted(nx.ancestors(G, "Improve_Attendance")))
    st.download_button("Neo4j Cypher", cypher(G), "knowledge_graph.cypher")
else:
    source = st.radio("Source", ["Training dataset", "New upload", "Manual entry"], horizontal=True)
    data = S.get("new") if source == "New upload" else df
    if data is None: st.info("Upload new students in Data Management."); st.stop()
    i = st.selectbox("Student (row ID, type to search)", data.index)
    row = data.loc[[i]].copy()
    if source == "Manual entry":
        st.caption("Other attributes are copied from the selected student.")
        for c, lo, hi in [("studytime", 1, 4), ("failures", 0, 4), ("absences", 0, 93), ("G1", 0, 20), ("G2", 0, 20)]:
            row[c] = st.slider(c, lo, hi, int(min(max(row[c].iloc[0], lo), hi)), key=f"{c}{i}")
    r = recommend(R, row)
    if source == "Training dataset" and i not in R["X_test"].index:
        st.warning("This student was used in training, so the prediction is optimistic.")
    cards({k: int(row[k].iloc[0]) for k in BASE})
    st.subheader("Model predictions")
    cards({"Risk": r["risk"], "Predicted G3": f"{r['g3']:.1f}", "Class probability": f"{r['proba'][r['risk']]:.0%}"})
    st.bar_chart(pd.Series(r["proba"]))
    st.subheader("Graph-based recommendations (manual weights)")
    st.write("Root causes:", ", ".join(r["causes"]) or "none detected")
    st.caption(f"High absences means ≥ {R['abs_limit']}; low study time = 1; low prior grades = (G1+G2)/2 < 10.")
    for name, score in r["ranked"]:
        with st.expander(f"{name}: score {score:.2f}", expanded=True):
            for target, p in r["paths"]:
                if target == name:
                    st.write(f"Student → {' → '.join(p)}" if r["causes"] else f"Student → {p[0]} → goal {p[1]} ← {name}")
            st.write("Intervention achieves:", ", ".join(R["G"][name]), "· Risk level aims for:", ", ".join(r["goals"]))
    if r["ranked"]:
        top = r["ranked"][0][0]
        path = next(p for t, p in r["paths"] if t == top)
        st.plotly_chart(graph_fig(R["G"], path + [r["goals"][0]] if r["causes"] and R["G"].has_edge(top, r["goals"][0]) else path))
    if st.button("Prepare results for all students in this source"):
        out = []
        for j in data.index:
            x = recommend(R, data.loc[[j]])
            out.append({"id": j, "risk": x["risk"], "predicted_G3": round(x["g3"], 2), "causes": "; ".join(x["causes"]),
                        "interventions": "; ".join(f"{n} {s:.2f}" for n, s in x["ranked"])})
        out = pd.DataFrame(out)
        buf = io.BytesIO(); out.to_excel(buf, index=False)
        st.download_button("CSV", out.to_csv(index=False), "predictions.csv")
        st.download_button("Excel", buf.getvalue(), "predictions.xlsx")
