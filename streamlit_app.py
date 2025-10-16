#!/usr/bin/env python
# coding: utf-8

# In[3]:


# streamlit_app.py
# ---------------------------------------------------------
# Youthspan Literature — Team DB (SQLite) Editor
# - Connect to local youthspan.db (default) or upload a .db
# - Filter, search, facet, edit inline, add, delete
# - Export the current filtered view to CSV (in-memory)
# ---------------------------------------------------------

import io
import os
import sqlite3
import tempfile
from contextlib import closing
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

# ---------- Page ----------
st.set_page_config(page_title="Youthspan DB Editor", layout="wide")
st.title("📚 Youthspan Literature — Team DB")

# ---------- Cacheable connection ----------
@st.cache_resource
def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def get_table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    with closing(conn.cursor()) as cur:
        cur.execute(f"PRAGMA table_info({table})")
        rows = cur.fetchall()
    return [r["name"] for r in rows]

def distinct_values(conn: sqlite3.Connection, table: str, column: str, limit: int = 250) -> List[Any]:
    with closing(conn.cursor()) as cur:
        cur.execute(
            f"""
            SELECT DISTINCT {column}
            FROM {table}
            WHERE {column} IS NOT NULL AND TRIM({column}) <> ''
            LIMIT {limit}
            """
        )
        return [r[0] for r in cur.fetchall()]

def min_max_year(conn: sqlite3.Connection, table: str, year_col: str = "published_year") -> Tuple[Any, Any]:
    try:
        q = f"""
        SELECT MIN(CAST({year_col} AS INTEGER)) AS miny,
               MAX(CAST({year_col} AS INTEGER)) AS maxy
        FROM {table}
        WHERE {year_col} IS NOT NULL AND TRIM({year_col}) <> ''
        """
        with closing(conn.cursor()) as cur:
            cur.execute(q)
            row = cur.fetchone()
        return (row[0], row[1]) if row and row[0] is not None else (None, None)
    except Exception:
        return (None, None)

def run_query_df(conn: sqlite3.Connection, q: str, params: Tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(q, conn, params=params)

def apply_filters_query(
    table: str,
    text_query: str,
    text_cols: List[str],
    year_range: Tuple[int, int] | None,
    year_col: str,
    equals_filters: Dict[str, Any],
) -> Tuple[str, Tuple]:
    where = []
    params: List[Any] = []

    # Free-text search across chosen columns
    if text_query:
        like_parts = []
        for c in text_cols:
            like_parts.append(f"LOWER({c}) LIKE ?")
            params.append(f"%{text_query.lower()}%")
        if like_parts:
            where.append("(" + " OR ".join(like_parts) + ")")

    # Year range
    if year_range and all(year_range):
        where.append(f"CAST({year_col} AS INTEGER) BETWEEN ? AND ?")
        params.extend([int(year_range[0]), int(year_range[1])])

    # Exact-match facets
    for col, val in equals_filters.items():
        if val:
            where.append(f"{col} = ?")
            params.append(val)

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    q = f"SELECT rowid AS _rowid_, * FROM {table} {where_sql} ORDER BY _rowid_"
    return q, tuple(params)

def update_rows(
    conn: sqlite3.Connection,
    table: str,
    original_df: pd.DataFrame,
    edited_df: pd.DataFrame,
    key_col: str = "_rowid_",
) -> int:
    """Diff by rowid and update only changed cells."""
    if original_df.empty:
        return 0

    orig = original_df.set_index(key_col)
    edit = edited_df.set_index(key_col)

    changed = 0
    with closing(conn.cursor()) as cur:
        for rid in edit.index:
            if rid not in orig.index:
                continue
            diffs: Dict[str, Any] = {}
            for col in edit.columns:
                if col == key_col:
                    continue
                v_new = edit.loc[rid, col]
                v_old = orig.loc[rid, col]
                # Treat NaN/None/"" as equivalent where sensible
                if (pd.isna(v_new) and pd.isna(v_old)) or (str(v_new) == str(v_old)):
                    continue
                diffs[col] = None if (isinstance(v_new, float) and pd.isna(v_new)) else v_new

            if diffs:
                sets = ", ".join([f"{c} = ?" for c in diffs.keys()])
                params = list(diffs.values()) + [int(rid)]
                cur.execute(f"UPDATE {table} SET {sets} WHERE rowid = ?", params)
                changed += 1
    conn.commit()
    return changed

def insert_row(conn: sqlite3.Connection, table: str, row_dict: Dict[str, Any]) -> None:
    cols = [c for c in row_dict.keys()]
    vals = [row_dict[c] for c in cols]
    placeholders = ", ".join(["?"] * len(cols))
    col_sql = ", ".join(cols)
    with closing(conn.cursor()) as cur:
        cur.execute(f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders})", vals)
    conn.commit()

def delete_rows(conn: sqlite3.Connection, table: str, rowids: List[int]) -> int:
    if not rowids:
        return 0
    with closing(conn.cursor()) as cur:
        cur.executemany(f"DELETE FROM {table} WHERE rowid = ?", [(int(r),) for r in rowids])
    conn.commit()
    return len(rowids)

# ---------- Sidebar: DB selection ----------
st.sidebar.header("Database")
default_db = "youthspan.db"

db_path: str | None = None
uploaded = st.sidebar.file_uploader("Upload a SQLite .db (optional)", type=["db", "sqlite"])
if uploaded is not None:
    # Save uploaded DB to a temporary file for this session
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    tfile.write(uploaded.read())
    tfile.flush()
    tfile.close()
    db_path = tfile.name
    st.sidebar.success(f"Using uploaded DB: {uploaded.name}")
elif os.path.exists(default_db):
    db_path = default_db
    st.sidebar.info(f"Using local DB: {default_db}")
else:
    st.sidebar.warning("No DB found. Place youthspan.db here or upload a .db.")
    st.stop()

table_name = st.sidebar.text_input("Table name", value="literature")

# ---------- Connect & inspect ----------
conn = get_connection(db_path)
try:
    columns = get_table_columns(conn, table_name)
except sqlite3.Error as e:
    st.error(f"Could not read table `{table_name}`: {e}")
    st.stop()

if not columns:
    st.warning(f"No columns found in `{table_name}`.")
    st.stop()

# Suggested defaults
default_text_cols = [c for c in columns if c in [
    "independent_variable", "dependent_variable", "link",
    "significant_notes_or_thoughts", "input_variable", "secondary_variable"
]]
year_col_default = "published_year" if "published_year" in columns else "(none)"

# ---------- Sidebar: Filters ----------
st.sidebar.header("Filters")

text_cols = st.sidebar.multiselect(
    "Text search columns",
    options=columns,
    default=default_text_cols or columns[: min(5, len(columns))]
)
free_text = st.sidebar.text_input("🔎 Search text", placeholder="e.g., protein, recovery, RCT")

year_col = st.sidebar.selectbox("Year column", options=["(none)"] + columns, index=(["(none)"] + columns).index(year_col_default))
year_range = None
if year_col != "(none)":
    ymin, ymax = min_max_year(conn, table_name, year_col)
    if ymin is not None and ymax is not None and ymin <= ymax:
        year_range = st.sidebar.slider("Year range", min_value=int(ymin), max_value=int(ymax), value=(int(ymin), int(ymax)))

facet_candidates = [c for c in ["obs_or_rct", "input_variable", "secondary_variable", "author"] if c in columns]
facet_cols = st.sidebar.multiselect("Facet columns (exact match)", options=[c for c in columns if c != year_col], default=facet_candidates)

facet_values: Dict[str, Any] = {}
for c in facet_cols:
    opts = ["(any)"] + distinct_values(conn, table_name, c)
    facet_values[c] = st.sidebar.selectbox(c, options=opts, index=0)
equals_filters = {c: (v if v != "(any)" else None) for c, v in facet_values.items()}

# ---------- Data view & edit ----------
st.subheader("Data")

# Build filtered query
yr_col_for_query = year_col if year_col != "(none)" else "published_year"
query_sql, query_params = apply_filters_query(
    table=table_name,
    text_query=free_text,
    text_cols=text_cols,
    year_range=year_range,
    year_col=yr_col_for_query,
    equals_filters=equals_filters,
)

df_original = run_query_df(conn, query_sql, query_params)
st.caption(f"Showing {len(df_original):,} rows")

edited_df = st.data_editor(
    df_original,
    num_rows="dynamic",
    width="stretch",     # <- replaces deprecated use_container_width
    key="data_editor",
    hide_index=True
)

c1, c2, c3 = st.columns([1, 1, 1])

with c1:
    if st.button("💾 Save edits to DB"):
        try:
            changed = update_rows(conn, table_name, df_original, edited_df, key_col="_rowid_")
            st.success(f"Saved {changed} updated row(s).")
        except Exception as e:
            st.error(f"Update failed: {e}")

with c2:
    to_delete = st.multiselect(
        "Select rows to delete (rowid)",
        options=df_original["_rowid_"].tolist() if not df_original.empty else []
    )
    if st.button("🗑️ Delete selected"):
        try:
            n = delete_rows(conn, table_name, to_delete)
            st.success(f"Deleted {n} row(s).")
            st.rerun()
        except Exception as e:
            st.error(f"Delete failed: {e}")

with c3:
    if not df_original.empty:
        # In-memory CSV download
        buf = io.BytesIO()
        df_original.to_csv(buf, index=False)
        st.download_button(
            "⬇️ Download filtered CSV",
            buf.getvalue(),
            file_name="literature_filtered.csv",
            mime="text/csv",
        )

# ---------- Add a new row ----------
st.subheader("Add New Record")
with st.form("add_form", clear_on_submit=True):
    new_vals: Dict[str, Any] = {}
    # show all table columns (except _rowid_)
    show_cols = [c for c in columns if c != "_rowid_"]
    per_row = 3
    chunks = [show_cols[i : i + per_row] for i in range(0, len(show_cols), per_row)]

    for chunk in chunks:
        cols = st.columns([1, 1, 1])
        for idx, col in enumerate(chunk):
            with cols[idx]:
                new_vals[col] = st.text_input(col, key=f"add_{col}")

    submitted = st.form_submit_button("➕ Insert Row")
    if submitted:
        try:
            insert_row(conn, table_name, new_vals)
            st.success("Row inserted.")
            st.rerun()
        except Exception as e:
            st.error(f"Insert failed: {e}")

st.markdown("---")
st.caption(
    "Tip: Keep a `published_year` column (TEXT or INTEGER) for the year slider. "
    "Edits & deletes use SQLite `rowid` under the hood."
)


# In[ ]:




