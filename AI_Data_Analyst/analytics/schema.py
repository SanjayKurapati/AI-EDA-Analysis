"""LLM schema analysis and deterministic column-type preparation."""
import json
import re
import pandas as pd
from services.api_clients import get_llm

def analyze_schema(df):
    prompt = f"""You are a senior data analyst. Classify each column strictly.

Columns: {df.columns.tolist()}
Sample (first 10 rows):
{df.head(10).to_string()}

Return ONLY valid JSON (no markdown, no explanation):
{{
  "column_name": {{
    "type": "numeric|categorical|datetime|text|ID|boolean",
    "useful": true|false,
    "cleaning": "brief note"
  }}
}}"""
    return get_llm().invoke(prompt).content


def parse_schema(text):
    try:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        return json.loads(text)
    except:
        return {}


def prepare_visual_data(df, schema=None):
    """Create a visualization-only copy with safe numeric/date detection.
    The uploaded dataframe itself is never modified.
    """
    work = df.copy()
    schema = schema or {}
    numeric_cols, categorical_cols, datetime_cols, id_cols = [], [], [], []

    for col in work.columns:
        declared = str(schema.get(col, {}).get("type", "")).lower()
        series = work[col]

        if declared == "id":
            id_cols.append(col)
            continue
        if declared == "boolean":
            continue

        # Real numeric dtype first.
        if pd.api.types.is_numeric_dtype(series):
            work[col] = pd.to_numeric(series, errors="coerce")
            numeric_cols.append(col)
            continue

        # AI-declared numeric or numeric-looking CSV strings.
        converted_num = pd.to_numeric(series, errors="coerce")
        non_null = int(series.notna().sum())
        num_valid = int(converted_num.notna().sum())
        if (declared == "numeric" or (non_null > 0 and num_valid / non_null >= 0.80)) and num_valid >= 2:
            work[col] = converted_num
            numeric_cols.append(col)
            continue

        # Datetime detection only for non-numeric columns.
        if declared == "datetime" or declared not in ["text", "categorical"]:
            converted_dt = pd.to_datetime(series, errors="coerce", format="mixed")
            dt_valid = int(converted_dt.notna().sum())
            if dt_valid >= 3 and dt_valid / max(non_null, 1) >= 0.70:
                work[col] = converted_dt
                datetime_cols.append(col)
                continue

        categorical_cols.append(col)

    return work, numeric_cols, categorical_cols, datetime_cols, id_cols
