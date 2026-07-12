import re

def clean_text(text):
    # Convert to lowercase
    text = text.lower()

    # Replace literal '\n' with a space
    text = text.replace("\\n", " ")

    # Replace real newline characters with a space
    text = text.replace("\n", " ")

    # Remove punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text