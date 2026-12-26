"""Full-dataset statistical and data-quality analysis."""
import numpy as np
import pandas as pd
from analytics.schema import prepare_visual_data

def df_snapshot(df, schema=None):
    work, numeric_cols, cat_cols, datetime_cols, _ = prepare_visual_data(df, schema)
    num = work[numeric_cols] if numeric_cols else pd.DataFrame(index=work.index)
    stats = {}
    if not num.empty:
        stats = num.describe().replace([np.inf, -np.inf], np.nan).round(3).to_dict()
    corr = {}
    if len(numeric_cols) >= 2:
        corr = num[numeric_cols].corr().replace([np.inf, -np.inf], np.nan).round(3).to_dict()
    return {
        "shape": list(df.shape),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing": {str(k): int(v) for k, v in df.isnull().sum().items() if int(v) > 0},
        "missing_pct": {str(k): round(float(v), 2) for k, v in (df.isnull().mean() * 100).items() if float(v) > 0},
        "duplicates": int(df.duplicated().sum()),
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "datetime_cols": datetime_cols,
        "stats": stats,
        "corr": corr,
    }


def _safe_numeric_series(df, col):
    values = pd.to_numeric(df[col], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def outlier_summary(df, numeric_cols):
    result = []
    for col in numeric_cols:
        values = _safe_numeric_series(df, col)
        if len(values) < 4 or values.nunique() < 2:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            count = int((values != q1).sum())
        else:
            count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        if count:
            result.append({
                "column": str(col),
                "count": count,
                "percent": round(count / len(values) * 100, 2),
                "min": float(values.min()),
                "max": float(values.max()),
            })
    return sorted(result, key=lambda x: x["count"], reverse=True)


def cleaning_suggestions(df, schema):
    """Suggest cleaning only; never changes the uploaded dataframe."""
    suggestions = []
    missing = df.isnull().sum()
    for col, count in missing[missing > 0].sort_values(ascending=False).items():
        suggestions.append(f"Missing values in **{col}**: {int(count)} ({count / max(len(df),1) * 100:.1f}%). Decide whether to impute, remove, or preserve them based on business meaning.")

    duplicates = int(df.duplicated().sum())
    if duplicates:
        suggestions.append(f"**{duplicates} duplicate rows** detected. Verify whether they are true duplicates before removing them.")

    for col in df.columns:
        s = df[col]
        if s.dtype == "object":
            numeric = pd.to_numeric(s, errors="coerce")
            non_null = int(s.notna().sum())
            if non_null >= 3 and numeric.notna().sum() / non_null >= 0.80:
                suggestions.append(f"**{col}** looks numeric but is stored as text. Consider converting it to a numeric type.")

    work, numeric_cols, categorical_cols, datetime_cols, _ = prepare_visual_data(df, schema)
    for item in outlier_summary(work, numeric_cols)[:5]:
        suggestions.append(f"**{item['column']}** has {item['count']} potential IQR outliers ({item['percent']:.1f}%). Investigate them before removing or capping values.")

    for col in categorical_cols:
        vals = work[col].dropna().astype(str).str.strip()
        if len(vals) and 1 < vals.nunique() <= 50:
            normalized = vals.str.lower()
            if normalized.nunique() < vals.nunique():
                suggestions.append(f"**{col}** contains case/format variants of the same category. Standardize labels if they represent the same business value.")

    if not suggestions:
        suggestions.append("No obvious cleaning action is required from the automated checks. Validate business-specific rules before making transformations.")
    return suggestions


def build_eda_summary(df, schema):
    work, numeric_cols, categorical_cols, datetime_cols, _ = prepare_visual_data(df, schema)
    num = work[numeric_cols] if numeric_cols else pd.DataFrame(index=work.index)

    top_correlations = []
    if len(numeric_cols) >= 2:
        corr = num[numeric_cols].corr()
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                v = corr.iloc[i, j]
                if pd.notna(v):
                    top_correlations.append({"x": str(corr.columns[i]), "y": str(corr.columns[j]), "correlation": round(float(v), 3)})
        top_correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    category_summary = {}
    for col in categorical_cols[:8]:
        vc = work[col].dropna().astype(str).value_counts().head(10)
        category_summary[str(col)] = {str(k): int(v) for k, v in vc.items()}

    stats = {}
    if not num.empty:
        stats = num.describe().replace([np.inf, -np.inf], np.nan).round(3).to_dict()

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_columns": [str(c) for c in categorical_cols],
        "datetime_columns": [str(c) for c in datetime_cols],
        "missing": {str(k): int(v) for k, v in df.isnull().sum().items() if int(v) > 0},
        "duplicates": int(df.duplicated().sum()),
        "statistics": stats,
        "top_correlations": top_correlations[:10],
        "category_summary": category_summary,
        "outliers": outlier_summary(work, numeric_cols)[:10],
        "cleaning_suggestions": cleaning_suggestions(df, schema),
    }
