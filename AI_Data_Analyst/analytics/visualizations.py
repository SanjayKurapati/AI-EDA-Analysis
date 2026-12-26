"""Chart construction, theme, and dataset-aware visualization selection."""
import json
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from analytics.schema import prepare_visual_data
from analytics.eda import _safe_numeric_series
from rag.retrieval import retrieve
from services.api_clients import get_llm

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#e2e8f0"),
    margin=dict(t=40, l=10, r=10, b=10),
    colorway=["#00e5ff","#7c3aed","#f59e0b","#10b981","#ef4444","#818cf8","#fb923c","#34d399"]
)


def apply_theme(fig):
    fig.update_layout(**PLOTLY_THEME)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False)
    return fig


def _safe_column(value, columns):
    """Return a real dataframe column name only when value is a hashable scalar."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, set, dict)):
        return None
    try:
        return value if value in columns else None
    except (TypeError, ValueError):
        return None


def _histogram_figure(series, title, x_title):
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2 or values.nunique() < 2:
        return None
    bins = min(25, max(5, int(np.sqrt(len(values)))))
    counts, edges = np.histogram(values.to_numpy(dtype=float), bins=bins)
    mask = counts > 0
    centers = ((edges[:-1] + edges[1:]) / 2)[mask]
    counts = counts[mask]
    fig = go.Figure(go.Bar(x=centers.tolist(), y=counts.tolist(), name="Count"))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title="Count", bargap=0.08)
    apply_theme(fig)
    return fig


def build_visual_from_spec(df, spec, schema=None):
    """Render a validated visual from the uploaded dataframe only."""
    try:
        work, numeric_cols, categorical_cols, datetime_cols, _ = prepare_visual_data(df, schema)
        typ = str(spec.get("type", "")).lower().strip()
        x = _safe_column(spec.get("x"), work.columns)
        y = _safe_column(spec.get("y"), work.columns)
        color = _safe_column(spec.get("color"), work.columns)
        title = spec.get("title") or "Data Visualization"

        if typ == "histogram":
            col = x if x in numeric_cols else (numeric_cols[0] if numeric_cols else None)
            return _histogram_figure(work[col], title, str(col)) if col else None

        if typ == "bar":
            cat = x if x in categorical_cols or x in datetime_cols else (categorical_cols[0] if categorical_cols else None)
            measure = y if y in numeric_cols else (numeric_cols[0] if numeric_cols else None)
            if not cat:
                return None
            if measure:
                data = work[[cat, measure]].dropna()
                if data.empty:
                    return None
                grouped = data.groupby(cat, dropna=False)[measure].mean().sort_values(ascending=False).head(15)
                if grouped.empty:
                    return None
                fig = go.Figure(go.Bar(x=[str(v) for v in grouped.index], y=grouped.to_numpy(dtype=float).tolist()))
                fig.update_layout(title=title, xaxis_title=str(cat), yaxis_title=f"Average {measure}")
            else:
                vc = work[cat].dropna().astype(str).value_counts().head(15)
                if vc.empty:
                    return None
                fig = go.Figure(go.Bar(x=vc.index.tolist(), y=vc.to_numpy(dtype=int).tolist()))
                fig.update_layout(title=title, xaxis_title=str(cat), yaxis_title="Count")
            apply_theme(fig)
            return fig

        if typ == "scatter":
            xc = x if x in numeric_cols else (numeric_cols[0] if numeric_cols else None)
            yc = y if y in numeric_cols and y != xc else next((c for c in numeric_cols if c != xc), None)
            if not xc or not yc:
                return None
            cols = [xc, yc] + ([color] if color in categorical_cols else [])
            data = work[cols].dropna(subset=[xc, yc])
            if len(data) < 3 or data[xc].nunique() < 2 or data[yc].nunique() < 2:
                return None
            fig = go.Figure()
            if color in categorical_cols:
                for value, group in data.groupby(color, dropna=False):
                    fig.add_trace(go.Scatter(x=group[xc].tolist(), y=group[yc].tolist(), mode="markers", name=str(value)))
            else:
                fig.add_trace(go.Scatter(x=data[xc].tolist(), y=data[yc].tolist(), mode="markers", name="Observations"))
            fig.update_layout(title=title, xaxis_title=str(xc), yaxis_title=str(yc))
            apply_theme(fig)
            return fig

        if typ == "line":
            xc = x if x in datetime_cols else (datetime_cols[0] if datetime_cols else None)
            yc = y if y in numeric_cols else (numeric_cols[0] if numeric_cols else None)
            if not xc or not yc:
                return None
            data = work[[xc, yc]].dropna().sort_values(xc)
            if len(data) < 3 or data[xc].nunique() < 3:
                return None
            grouped = data.groupby(xc, as_index=False)[yc].mean()
            fig = go.Figure(go.Scatter(x=grouped[xc].tolist(), y=grouped[yc].tolist(), mode="lines+markers", name=str(yc)))
            fig.update_layout(title=title, xaxis_title=str(xc), yaxis_title=str(yc))
            apply_theme(fig)
            return fig


        if typ == "box":
            col = y if y in numeric_cols else (x if x in numeric_cols else (numeric_cols[0] if numeric_cols else None))
            if not col:
                return None
            values = _safe_numeric_series(work, col)
            if len(values) < 4 or values.nunique() < 2:
                return None
            fig = go.Figure(go.Box(y=values.tolist(), name=str(col), boxpoints="outliers"))
            fig.update_layout(title=title, yaxis_title=str(col))
            apply_theme(fig)
            return fig

        if typ in ["pie", "donut"]:
            col = x if x in categorical_cols else (categorical_cols[0] if categorical_cols else None)
            if not col:
                return None
            vc = work[col].dropna().astype(str).value_counts().head(8)
            if vc.empty or len(vc) < 2:
                return None
            fig = go.Figure(go.Pie(labels=vc.index.tolist(), values=vc.to_numpy(dtype=int).tolist(), hole=0.45 if typ == "donut" else 0))
            fig.update_layout(title=title)
            apply_theme(fig)
            return fig
    except Exception:
        return None
    return None


def build_visual_plan(df, schema, rag_index=None, rag_chunks=None, embedder=None):
    """Ask the LLM, grounded by RAG, which few visuals matter; validate locally."""
    work, numeric_cols, categorical_cols, datetime_cols, _ = prepare_visual_data(df, schema)
    rag_context = ""
    if rag_index is not None and rag_chunks and embedder:
        try:
            retrieved = retrieve("most useful EDA visualizations, important metrics, categories, relationships and trends", rag_index, rag_chunks, embedder, top_k=8)
            rag_context = "\n\n---\n".join(retrieved)
        except Exception:
            rag_context = ""
    elif rag_chunks:
        rag_context = "\n\n---\n".join(rag_chunks[:8])

    profile = {
        "shape": list(df.shape),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "sample": df.head(5).to_dict(orient="records"),
    }
    prompt = f"""Choose only the most useful EDA visuals for this uploaded CSV.

RAG evidence:
{rag_context}

Verified profile:
{json.dumps(profile, default=str)}

Return ONLY JSON:
{{"visualizations":[{{"type":"histogram|bar|scatter|line|box|donut","x":null,"y":null,"color":null,"title":"...","reason":"..."}}]}}

Rules:
- Maximum 4 visuals.
- Use exact column names only.
- No duplicate visuals.
- Do not choose a chart unless its required data exists.
- Prefer business-useful visuals over generic visuals.
- Line requires a real datetime column and numeric measure.
- Scatter requires two useful numeric columns.
- Donut requires a low-cardinality categorical column.
- Histogram requires a numeric column.
- Bar requires a useful category and, when possible, a numeric measure.
- Box only when numeric outliers are relevant.
- Never invent data or columns."""
    try:
        raw = get_llm().invoke(prompt).content
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        plan = json.loads(raw).get("visualizations", [])
    except Exception:
        plan = []

    valid = []
    seen = set()
    for spec in plan:
        if not isinstance(spec, dict):
            continue
        typ = str(spec.get("type", "")).lower().strip()
        x = _safe_column(spec.get("x"), work.columns)
        y = _safe_column(spec.get("y"), work.columns)
        color = _safe_column(spec.get("color"), work.columns)
        candidate = {"type": typ, "x": x, "y": y, "color": color,
                     "title": spec.get("title") or "Data Visualization",
                     "reason": spec.get("reason") or "Useful view of the uploaded data."}
        # Validate by actually building the figure before displaying it.
        if typ == "histogram" and not numeric_cols:
            continue
        if typ == "bar" and not categorical_cols:
            continue
        if typ == "scatter" and len(numeric_cols) < 2:
            continue
        if typ == "line" and not (datetime_cols and numeric_cols):
            continue
        if typ == "box" and not numeric_cols:
            continue
        if typ == "donut" and not categorical_cols:
            continue
        key = (typ, x, y, color)
        if key in seen:
            continue
        candidate_fig = build_visual_from_spec(df, candidate, schema)
        if candidate_fig is not None:
            candidate["_fig"] = candidate_fig
            valid.append(candidate)
            seen.add(key)
        if len(valid) >= 4:
            break

    # Deterministic fallback if the AI planner cannot produce a valid plan.
    fallback = []
    if datetime_cols and numeric_cols:
        fallback.append({"type":"line", "x":datetime_cols[0], "y":numeric_cols[0], "color":None,
                         "title":f"{numeric_cols[0]} Over Time", "reason":"A time trend is supported by the uploaded date and numeric fields."})
    if numeric_cols:
        fallback.append({"type":"histogram", "x":numeric_cols[0], "y":None, "color":None,
                         "title":f"Distribution of {numeric_cols[0]}", "reason":"Shows the distribution of an important numeric field."})
    if categorical_cols:
        fallback.append({"type":"bar", "x":categorical_cols[0], "y":numeric_cols[0] if numeric_cols else None, "color":None,
                         "title":f"{categorical_cols[0]} Breakdown", "reason":"Shows the distribution of an important category."})

    if not valid:
        for candidate in fallback:
            fig = build_visual_from_spec(df, candidate, schema)
            if fig is not None:
                candidate["_fig"] = fig
                valid.append(candidate)
                if len(valid) >= 4:
                    break
    return valid


def build_viz_from_intent(df, intent_json, schema=None):
    return build_visual_from_spec(df, intent_json, schema)


def infer_chart_intent_from_question(question, df, schema=None):
    q = question.lower()
    work, numeric_cols, categorical_cols, datetime_cols, _ = prepare_visual_data(df, schema)
    mentioned = next((c for c in work.columns if str(c).lower() in q), None)
    if any(k in q for k in ["scatter", "relationship", " vs ", "versus"]):
        x = mentioned if mentioned in numeric_cols else (numeric_cols[0] if numeric_cols else None)
        y = next((c for c in numeric_cols if c != x), None)
        return {"type":"scatter", "x":x, "y":y, "title":"Data Relationship"}
    if any(k in q for k in ["histogram", "distribution", "distribute"]):
        return {"type":"histogram", "x":mentioned if mentioned in numeric_cols else None, "title":f"Distribution of {mentioned}" if mentioned else "Numeric Distribution"}
    if any(k in q for k in ["pie", "donut", "proportion", "share"]):
        return {"type":"donut" if "donut" in q else "pie", "x":mentioned if mentioned in categorical_cols else None, "title":"Category Breakdown"}
    if any(k in q for k in ["bar chart", "bar graph", "compare", "top ", "by category", "count by"]):
        return {"type":"bar", "x":mentioned if mentioned in categorical_cols else None, "y":None, "title":"Category Comparison"}
    if any(k in q for k in ["trend", "over time", "time series", "timeline"]):
        return {"type":"line", "x":datetime_cols[0] if datetime_cols else None, "y":mentioned if mentioned in numeric_cols else (numeric_cols[0] if numeric_cols else None), "title":"Trend Over Time"}
    if any(k in q for k in ["box plot", "boxplot", "outlier"]):
        return {"type":"box", "y":mentioned if mentioned in numeric_cols else None, "title":"Outlier / Box Plot"}
    return None
