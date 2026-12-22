"""Streamlit interface for saved Customer Feedback Analyzer models."""
import streamlit as st
from src.prediction import FeedbackPredictor

st.set_page_config(page_title="Customer Feedback Analyzer", page_icon="💬", layout="centered")
st.title("AI-Powered Customer Feedback Analyzer")
st.caption("Local predictions from the trained sentiment, complaint, and priority models.")

@st.cache_resource
def load_predictor():
    return FeedbackPredictor()

with st.form("feedback_form"):
    feedback = st.text_area("Customer feedback", placeholder="Describe the customer's experience…", height=150)
    left, right = st.columns(2)
    with left:
        channel = st.selectbox("Channel", ["Website", "Phone", "Email", "Mobile App", "In Store"])
        customer_type = st.selectbox("Customer type", ["New", "Returning", "Loyal"])
    with right:
        order_value = st.number_input("Order value", min_value=0.0, value=50.0, step=1.0)
        days = st.number_input("Days as customer", min_value=0, value=30, step=1)
    submitted = st.form_submit_button("Analyze feedback", type="primary")

if submitted:
    try:
        results = load_predictor().analyze(feedback, channel, customer_type, order_value, days)
        columns = st.columns(3)
        for column, (title, result) in zip(columns, results.items()):
            with column:
                st.subheader(title.replace("_", " ").title())
                st.metric("Prediction", result.label)
                if result.confidence is not None:
                    st.caption(f"Model confidence: {result.confidence:.1%}")
        st.info("Priority is probabilistic: identical feedback text had conflicting priority labels in the source data.")
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
    except Exception:
        st.error("The analysis could not be completed. Check that the saved model files are available and try again.")

