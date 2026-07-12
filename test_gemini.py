from gemini_utils import generate_response

reply = generate_response(
    "I can't login to my account after changing my password.",
    "Incident",
    "High",
    "Technical Support"
)

print(reply)