from pathlib import Path
import pandas as pd
import streamlit as st
from modules.agents import RetailMultiAgentSystem
from modules.analytics import (
    build_charts,
    build_predictions_csv_bytes,
    classify_reviews,
    load_and_clean_orders,
)
from modules.rag_engine import PolicyRAGEngine

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"
STYLE_PATH = BASE_DIR / "style" / "theme.css"

st.set_page_config(page_title="PakRetail BI OS", layout="wide")


def load_css(path: Path) -> None:
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def policy_eligibility_check(
    city: str, product: str, days_since_delivery: int, is_opened: bool, is_defect: bool
) -> dict:
    sla = "2–4 business days" if city in {"Karachi", "Lahore"} else "3–6 business days"
    warranty = "6 months" if product in {"Speaker", "Earbuds", "Headphones"} else "12 months"

    if is_defect:
        if days_since_delivery <= 7:
            verdict = "Eligible for Replacement (confirmed manufacturing defect within 7 days)."
            source = "Warranty_Policy.txt"
        else:
            verdict = f"Eligible for Repair under warranty ({warranty})."
            source = "Warranty_Policy.txt + Product_Catalog.txt"
    else:
        if product == "Earbuds" and is_opened:
            verdict = "Not eligible for return due to change of mind (opened earbuds excluded)."
            source = "Return_Policy.txt"
        elif not is_opened and days_since_delivery <= 14:
            verdict = "Eligible for Return within 14 days with proof of purchase."
            source = "Return_Policy.txt"
        else:
            verdict = "Check proof of purchase / Order Fulfillment 48-hour claim window."
            source = "Order_Fulfillment.txt"

    return {"sla": sla, "warranty": warranty, "verdict": verdict, "source": source}


SAMPLE_QUERIES = [
    "What is the total revenue of the company?",
    "Which product generated the highest revenue?",
    "Which city has the highest sales?",
    "Which product has the highest defect complaint rate?",
    "What is the company's return policy?",
    "What is the warranty period for earbuds?",
    "Can a customer return an opened product?",
    "Which products should management investigate first?",
    "Analyze customer complaints and recommend improvements.",
    "Generate an overall business performance summary.",
]


@st.cache_data
def load_datasets():
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    reviews = pd.read_csv(DATA_DIR / "reviews.csv")
    examples_path = DATA_DIR / "example.csv"
    examples = pd.read_csv(examples_path) if examples_path.exists() else None
    return orders, products, reviews, examples


@st.cache_resource
def get_rag():
    return PolicyRAGEngine(str(DOCS_DIR))


load_css(STYLE_PATH)

top_left, top_right = st.columns([4, 1.2])
with top_left:
    st.markdown(
        """
        <div class="editorial-header">
          <div>
            <div class="editorial-kicker">Pakistan Retail BI • Bilingual Agent OS</div>
            <h1>PakRetail Intelligence OS</h1>
            <p class="editorial-sub">Completed-Order Revenue • Few-Shot Review Classifier • Policy RAG • Multi-Agent System</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_right:
    language = (
        st.segmented_control(
            "Response Language",
            ["English", "Roman Urdu"],
            default="English",
            key="lang_choice",
        )
        or "English"
    )
    st.caption(f"Active mode: **{language}**")

raw_orders, raw_products, raw_reviews, examples_df = load_datasets()
all_orders, completed_orders, summary = load_and_clean_orders(raw_orders, raw_products)
rag = get_rag()

if "classified_reviews" not in st.session_state:
    st.session_state.classified_reviews = None

st.markdown(
    f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Completed Revenue</div>
        <div class="kpi-value">PKR {summary['completed_revenue_pkr']:,.0f}</div>
        <div class="kpi-meta">{summary['completed_orders']:,} completed orders</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Leakage (Cancel/Return)</div>
        <div class="kpi-value">PKR {summary['leakage_revenue_pkr']:,.0f}</div>
        <div class="kpi-meta alert">{summary['duplicates_removed']} duplicates removed</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Top City</div>
        <div class="kpi-value">{summary['top_city']}</div>
        <div class="kpi-meta">Highest completed sales</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Reviews Queue</div>
        <div class="kpi-value">{len(raw_reviews):,}</div>
        <div class="kpi-meta">predictions.csv ready</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Analytics & Classification", "Policy RAG + Checker", "Multi-Agent System", "Architecture"]
)

with tab1:
    b1, b2 = st.columns([1.2, 1.2])
    run_fast = b1.button("Fast Demo Classify (First 120)", type="secondary")
    run_all = b2.button("Classify All 1,200 Reviews", type="primary")

    if run_fast or run_all:
        limit = 120 if run_fast else None
        with st.spinner(f"Classifying {'120' if run_fast else 'all 1,200'} reviews..."):
            st.session_state.classified_reviews = classify_reviews(
                raw_reviews, examples_df=examples_df, batch_size=80, max_reviews=limit
            )

    rev_df = st.session_state.classified_reviews
    charts = build_charts(completed_orders, all_orders, rev_df)

    r1c1, r1c2 = st.columns(2)
    r1c1.plotly_chart(charts["top_products"], width="stretch")
    r1c2.plotly_chart(charts["monthly_trend"], width="stretch")

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.plotly_chart(charts["city_sales"], width="stretch")
    r2c2.plotly_chart(charts["channel_sales"], width="stretch")
    r2c3.plotly_chart(charts["order_status"], width="stretch")

    if rev_df is not None:
        c_left, c_right = st.columns(2)
        c_left.plotly_chart(charts["review_cats"], width="stretch")
        if "defect_rates" in charts:
            c_right.plotly_chart(charts["defect_rates"], width="stretch")

        st.dataframe(rev_df[["review_id", "predicted_label"]].head(50), width="stretch")
        st.download_button(
            "Download predictions.csv",
            build_predictions_csv_bytes(rev_df),
            file_name="predictions.csv",
            mime="text/csv",
        )

with tab2:
    q_rag = st.text_input("Ask a policy question", "What is the warranty period for earbuds?")
    if st.button("Retrieve Policy Answer"):
        res = rag.answer(q_rag, language=language)
        st.markdown(res["answer"])
        if res.get("citations"):
            st.info("Sources: " + ", ".join(res["citations"]))

    with st.expander("Instant Policy Eligibility Checker (SLA / Return / Warranty)"):
        ec1, ec2, ec3 = st.columns(3)
        city = ec1.selectbox("City", ["Karachi", "Lahore", "Islamabad", "Multan", "Peshawar"])
        product = ec2.selectbox(
            "Product",
            sorted(raw_products["product_name"].unique())
            if "product_name" in raw_products.columns
            else ["Earbuds", "Cooler", "Fan"],
        )
        days = ec3.number_input("Days since delivery", min_value=0, max_value=365, value=5)
        ec4, ec5 = st.columns(2)
        opened = ec4.checkbox("Item opened", value=True)
        defect = ec5.checkbox("Manufacturing defect reported", value=True)
        chk = policy_eligibility_check(city, product, int(days), opened, defect)
        st.success(f"**Verdict:** {chk['verdict']}")
        st.caption(f"Delivery SLA: {chk['sla']} • Warranty: {chk['warranty']} • Source: {chk['source']}")

with tab3:
    selected_q = st.selectbox("Sample Queries", SAMPLE_QUERIES)
    query = st.text_input("Query", value=selected_q)
    if st.button("Run Multi-Agent System", type="primary"):
        active_reviews = (
            st.session_state.classified_reviews
            if st.session_state.classified_reviews is not None
            else classify_reviews(raw_reviews.head(120), examples_df=examples_df, batch_size=80)
        )
        agent_sys = RetailMultiAgentSystem(completed_orders, active_reviews, rag)
        with st.spinner(f"Agents collaborating in {language}..."):
            out = agent_sys.run(query, language=language)
        st.markdown("### Final Response")
        st.write(out["recommendation"])
        with st.expander("Agent Handoff Trace"):
            st.write("Route:", " → ".join(out["route"]))
            st.write("Analyst:", out["analyst"])
            st.write("Classifier:", out["classification"])
            st.write("Knowledge:", out["rag"]["answer"])

with tab4:
    st.graphviz_chart(
        """
        digraph G {
            rankdir=LR;
            bgcolor="transparent";
            node [shape=box, style="rounded,filled", fillcolor="#FFFDF9", color="#C2410C", fontcolor="#1C1917"];
            edge [color="#0F766E"];
            Data[label="data/*.csv"];
            Docs[label="docs/*.txt"];
            Analytics[label="analytics.py\\n(Completed Rev + Classifier)"];
            RAG[label="rag_engine.py\\n(TF-IDF + Gemini)"];
            Mgr[label="Manager Agent"];
            Rec[label="Recommendation Agent"];
            Data -> Analytics -> Mgr;
            Docs -> RAG -> Mgr;
            Mgr -> Rec;
        }
        """,
        width="stretch",
    )
