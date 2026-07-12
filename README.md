# 🎫 SupportSense AI

SupportSense AI is a machine learning-based customer support ticket triage system that automatically analyzes customer tickets and predicts:

- 🎫 Ticket Type
- ⚡ Ticket Priority
- 👨‍💻 Assigned Support Team

It also uses **Google Gemini AI** to generate a professional customer response with suggested resolutions and internal support notes.

---

## Features

- Clean and preprocess customer support tickets
- Predict ticket type using Machine Learning
- Predict ticket priority
- Predict the appropriate support team
- Generate AI-powered customer responses using Gemini
- Simple and interactive Streamlit web application

---

## 🛠 Tech Stack

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit
- Google Gemini API
- Joblib

---

## Project Structure

```
SupportSense_AI/
│
├── data/
├── models/
├── screenshots/
├── app.py
├── gemini_utils.py
├── train_all_models.py
├── utils.py
├── requirements.txt
└── README.md
```

---

## Screenshots

### Home Page

![Home Page](screenshots/home%20page.jpeg)

---

### Ticket Input

![Input Field](screenshots/Input%20Field.jpeg)

---

### Prediction Results

![Result](screenshots/Result.jpeg)

---

### AI Response

![AI Response](screenshots/AI%20Response.jpeg)

---

### Billing Ticket Example

![Billing Test](screenshots/Output-case-2.png)

---

### Project Overview

![Project Overview](screenshots/Project%20Overview.jpeg)

---

## How to Run

Clone the repository

```bash
git clone https://github.com/RANJITHA1706/SupportSense_AI.git
```

Install the required packages

```bash
pip install -r requirements.txt
```

Add your Gemini API key in:

```
.streamlit/secrets.toml
```

```toml
GEMINI_API_KEY="YOUR_API_KEY"
```

Run the application

```bash
streamlit run app.py
```

---

## Model Performance

| Model | Accuracy |
|--------|---------:|
| Ticket Type | **83.7%** |
| Priority | **55.0%** |
| Support Team | **47.1%** |

---

## Future Improvements

- Improve priority and support team prediction using transformer-based models.
- Add multilingual ticket support.
- Deploy the application on Streamlit Community Cloud.

---

##  Author

**Ranjitha H**

GitHub: https://github.com/RANJITHA1706