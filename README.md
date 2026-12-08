
# 📚 Offline Smart Learning Assistant

## AI for Inclusive Education

An AI-powered educational application that converts
educational passages into simple summaries and
multiple-choice questions.

## 🎯 Problem Statement

Students in underserved and low-connectivity regions
often have limited access to study support and
educational resources.

## 💡 Proposed Solution

The Smart Learning Assistant processes educational
passages and generates:

- Simple educational summaries
- Three multiple-choice questions
- Four options for every question
- Correct answers
- Model performance information

## 🛠️ Technology Stack

- Python
- Streamlit
- Hugging Face Transformers
- Google FLAN-T5 Small
- PyTorch

## ✨ Features

- Accepts 150–300 word passages
- Automatic summary generation
- Quiz generation
- Duplicate question validation
- Inference time measurement
- Local model inference

## 🚀 Run Locally

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## 📂 Project Structure

Offline_Smart_Learning_Assistant/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

## 📌 Note

The application uses local PyTorch model inference.
The Streamlit Cloud deployment requires internet
for hosting and initial model download.

This prototype does not yet implement ExecuTorch.
