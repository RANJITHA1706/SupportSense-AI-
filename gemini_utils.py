from google import genai
import streamlit as st

API_KEY = st.secrets["GEMINI_API_KEY"]

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash"


def generate_response(ticket, ticket_type, priority, support_team):

    prompt = f"""
You are an expert customer support engineer.

Analyze the following ticket.

Ticket Type: {ticket_type}
Priority: {priority}
Support Team: {support_team}

Customer Ticket:
{ticket}

Return your answer in exactly this format.

## Customer Response
(Professional response to the customer)

## Suggested Resolution
- Step 1
- Step 2
- Step 3

## Estimated Resolution Time
(Give a realistic estimate)

## Internal Agent Notes
(Notes visible only to the support team)

Keep everything concise and professional.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text