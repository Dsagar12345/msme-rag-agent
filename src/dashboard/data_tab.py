# src/dashboard/data_tab.py
"""The Data and SQL tab: ready-made questions, the SQL that answers each one, and the tables."""
from contextlib import closing
from html import escape

import streamlit as st

from src.dashboard.formatting import readable
from src.database import db

# Question, query file, and the SQL it shows
QUESTIONS = {
    "Which business files on time most often?": ("business_comparison", "Grouping and ranking"),
    "Did sales grow on the year before?": ("year_on_year", "Joining a table to itself"),
    "How much tax credit is going unused?": ("unused_credit", "A running total"),
    "Which months ran short of cash?": ("cash_shortfalls", "A common table expression"),
}
TABLES = {
    "businesses": "One row for each business",
    "gst_returns": "One row for each monthly return",
    "bank_transactions": "One row for each bank entry",
}


@st.cache_data
def describe_table(name: str) -> tuple[int, list[tuple]]:
    """The number of rows in a table, and the name and type of each column."""
    with closing(db.connect()) as connection:
        rows = connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        columns = [(column["name"], column["type"].lower())
                   for column in connection.execute(f"PRAGMA table_info({name})")]
    return rows, columns


def render(business: dict):
    st.subheader("Ask the database", anchor=False)
    question = st.selectbox("Question", QUESTIONS)
    query_name, technique = QUESTIONS[question]

    result = db.run_query(query_name, business["business_id"])
    scope = "All three businesses" if query_name == "business_comparison" else business["name"]
    st.markdown(f"**Result**  \n:gray[{scope}]")
    if result.empty:
        st.markdown("No months match.")
    else:
        st.dataframe(readable(result), hide_index=True, height=min(35 * (len(result) + 1) + 3, 318))
    st.markdown(f"**SQL**  \n:gray[{technique}]")
    st.code(db.load_query(query_name).strip(), language="sql", wrap_lines=True)

    st.space("small")
    st.subheader("How the data is stored", anchor=False)
    st.markdown(
        "Three tables in a SQLite database. Totals and days late are worked out when they're needed, "
        "so they can't disagree with the returns they come from. The database rejects impossible "
        "figures, such as using more tax credit than the tax due."
    )
    for place, (name, description) in zip(st.columns(3, gap="large"), TABLES.items()):
        rows, columns = describe_table(name)
        items = "".join(
            f'<li>{escape(column)} <span class="type">{escape(kind)}</span></li>' for column, kind in columns
        )
        with place:
            st.markdown(f"**{name}**  \n:gray[{description}. {rows} rows.]")
            st.html(f'<ul class="table-columns">{items}</ul>')
