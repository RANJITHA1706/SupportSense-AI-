import streamlit as st
import joblib

from utils import clean_text
from gemini_utils import generate_response

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SupportSense AI",
    page_icon="🎫",
    layout="wide"
)

# =====================================================
# LOAD MODELS
# =====================================================

type_model = joblib.load("models/type_classifier.pkl")
priority_model = joblib.load("models/priority_classifier.pkl")
queue_model = joblib.load("models/queue_classifier.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🎫 SupportSense AI")

    st.markdown("---")

    st.subheader("📌 About Project")

    st.write("""
This application automates customer support ticket triage using
Machine Learning and Generative AI.

### Technologies
- Python
- Scikit-Learn
- TF-IDF
- Logistic Regression
- Google Gemini
- Streamlit
""")

    st.markdown("---")

    st.subheader("📊 Dataset")

    st.metric(
        label="English Tickets",
        value="16,338"
    )

    st.markdown("---")

    st.subheader("📈 Model Performance")

    st.metric("Ticket Type", "83.7%")
    st.metric("Priority", "55.0%")
    st.metric("Support Team", "47.1%")

# =====================================================
# HEADER
# =====================================================

st.title("🎫 SupportSense AI")

st.caption(
    "Intelligent Customer Support Ticket Triage & Response System"
)

st.info(
"""
### 🚀 Features

✅ Predict Ticket Type

✅ Predict Ticket Priority

✅ Predict Assigned Support Team

✅ Generate AI Customer Response using Gemini
"""
)

st.divider()

# =====================================================
# INPUT SECTION
# =====================================================

st.subheader("📝 Enter Customer Support Ticket")

ticket = st.text_area(
    label="",
    height=220,
    placeholder="Example: I can't login to my account after changing my password."
)

analyze = st.button(
    "🚀 Analyze Ticket",
    use_container_width=True
)
# =====================================================
# ANALYZE TICKET
# =====================================================

if analyze:

    if ticket.strip() == "":
        st.warning("⚠ Please enter a customer support ticket.")

    else:

        # ---------------------------------------------
        # CLEAN TEXT
        # ---------------------------------------------

        cleaned_ticket = clean_text(ticket)

        # ---------------------------------------------
        # TF-IDF
        # ---------------------------------------------

        ticket_vector = vectorizer.transform([cleaned_ticket])

        # ---------------------------------------------
        # MODEL PREDICTIONS
        # ---------------------------------------------

        ticket_type = type_model.predict(ticket_vector)[0]
        priority = priority_model.predict(ticket_vector)[0]
        support_team = queue_model.predict(ticket_vector)[0]

        # ---------------------------------------------
        # CONFIDENCE SCORES
        # ---------------------------------------------

        type_confidence = (
            type_model.predict_proba(ticket_vector).max() * 100
        )

        priority_confidence = (
            priority_model.predict_proba(ticket_vector).max() * 100
        )

        queue_confidence = (
            queue_model.predict_proba(ticket_vector).max() * 100
        )

        # ---------------------------------------------
        # GEMINI AI RESPONSE
        # ---------------------------------------------

        with st.spinner("🤖 Generating AI response..."):

            ai_reply = generate_response(
                ticket,
                ticket_type,
                priority,
                support_team
            )

        st.success("✅ Ticket analyzed successfully!")

        st.divider()

        # =============================================
        # PREDICTION RESULTS
        # =============================================

        col1, col2, col3 = st.columns(3)

        # ---------------------------------------------
        # Ticket Type
        # ---------------------------------------------

        with col1:

            st.metric(
                label="🎫 Ticket Type",
                value=ticket_type
            )

            st.progress(type_confidence / 100)

            st.caption(
                f"Confidence : {type_confidence:.2f}%"
            )

        # ---------------------------------------------
        # Priority
        # ---------------------------------------------

        with col2:

            st.metric(
                label="⚡ Priority",
                value=priority.title()
            )

            st.progress(priority_confidence / 100)

            st.caption(
                f"Confidence : {priority_confidence:.2f}%"
            )

        # ---------------------------------------------
        # Support Team
        # ---------------------------------------------

        with col3:

            st.metric(
                label="👨‍💻 Support Team",
                value=support_team
            )

            st.progress(queue_confidence / 100)

            st.caption(
                f"Confidence : {queue_confidence:.2f}%"
            )

        st.divider()
                # =====================================================
        # TICKET SUMMARY
        # =====================================================

        st.subheader("📋 Ticket Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.success(f"**Ticket Type:** {ticket_type}")

            st.warning(f"**Priority:** {priority.title()}")

        with summary_col2:

            st.info(f"**Assigned Team:** {support_team}")

            st.write("✅ Ticket analyzed successfully using Machine Learning.")

        st.divider()

        # =====================================================
        # AI RESPONSE
        # =====================================================

        st.subheader("🤖 AI Support Assistant")

        st.markdown(ai_reply)

        st.divider()

        # =====================================================
        # ORIGINAL TICKET
        # =====================================================

        with st.expander("📝 View Original Ticket"):

            st.write(ticket)

        # =====================================================
        # ABOUT PROJECT
        # =====================================================

        with st.expander("📌 About This Project"):

            st.markdown("""

### 🎯 Project Overview

SupportSense AI is an intelligent customer support ticket triage system.

It automatically:

- 🎫 Predicts Ticket Type
- ⚡ Predicts Ticket Priority
- 👨‍💻 Predicts Assigned Support Team
- 🤖 Generates an AI-powered customer response using Google Gemini

---

### 🧠 Machine Learning

- TF-IDF Vectorization
- Logistic Regression
- Scikit-Learn

---

### 🤖 Generative AI

- Google Gemini 3.5 Flash

---

### 💻 Technologies Used

- Python
- Pandas
- Streamlit
- Scikit-Learn
- Joblib
- Google Gemini API

""")

        st.divider()

        # =====================================================
        # FOOTER
        # =====================================================

        st.markdown(
            """
---
<center>

### 🎫 SupportSense AI

Built using **Python • Scikit-Learn • Streamlit • Google Gemini**

Made for AI-powered Customer Support Automation

</center>
""",
            unsafe_allow_html=True,
        )