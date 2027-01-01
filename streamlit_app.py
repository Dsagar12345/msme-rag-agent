# streamlit_app.py
"""The MSME RAG Agent dashboard.

Start it from the project folder:

    streamlit run streamlit_app.py
"""
import streamlit as st
from dotenv import load_dotenv

from src.dashboard import ask_tab, data_tab, health_tab
from src.dashboard.style import apply_style
from src.database import db

REPO_URL = "https://github.com/Dsagar12345/msme-rag-agent"

load_dotenv()
st.set_page_config(page_title="MSME RAG Agent", page_icon=":material/approval:", layout="wide")
apply_style()


@st.cache_resource(show_spinner="Setting up the sample data")
def prepare_database():
    """Creates the database the first time the app runs on a new machine, and again if the sample data has changed."""
    try:
        db.connect().close()
    except db.DatabaseNotBuilt:
        from src.data_pipeline.generate_synthetic_data import generate_all_data

        generate_all_data()


prepare_database()
businesses = {business["business_id"]: business for business in db.list_businesses()}

# ── Header ─────────────────────────────────────────────────────────
st.title("MSME RAG Agent", anchor=False)
st.markdown(
    "Answers tax, loan and scheme questions for small Indian businesses, and shows the "
    f"source behind every answer. [See the code on GitHub]({REPO_URL})"
)

business_id = st.segmented_control(
    "Business", list(businesses), format_func=lambda key: businesses[key]["name"],
    default=next(iter(businesses)), required=True,
)
business = businesses[business_id]
st.html(
    f"""<p class="about-business">{business['industry']} business in {business['state']}.
        The three businesses and all their figures are made up.</p>"""
)

# ── Tabs ───────────────────────────────────────────────────────────
ask, health, data = st.tabs(["Ask a question", "Financial health", "Data and SQL"])
with health:
    health_tab.render(business)
with data:
    data_tab.render(business)
# Last, because an answer takes several seconds and the other tabs shouldn't wait for it
with ask:
    ask_tab.render(business)
