
import streamlit as st
import torch
import time
import re

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Offline Smart Learning Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------------------------------------
# APPLICATION TITLE
# ---------------------------------------

st.title("📚 Offline Smart Learning Assistant")

st.subheader("AI for Inclusive Education")

st.write(
    "Convert educational passages into simple summaries "
    "and multiple-choice questions."
)

st.info(
    "Enter an educational passage containing 150–300 words."
)

# ---------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------

MODEL_NAME = "google/flan-t5-small"

# ---------------------------------------
# LOAD MODEL
# ---------------------------------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    return tokenizer, model


# ---------------------------------------
# SUMMARY GENERATION
# ---------------------------------------

def generate_summary(passage, tokenizer, model):

    prompt = f"""
    Summarize the following educational passage
    in simple English for students.

    Include all important facts and main ideas.

    Passage:
    {passage}

    Summary:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=130,
            num_beams=4,
            do_sample=False
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()


# ---------------------------------------
# GENERATE ONE MCQ
# ---------------------------------------

def generate_one_question(
    passage,
    tokenizer,
    model,
    question_number,
    focus
):

    prompt = f"""
    Based only on the passage below, create one
    educational multiple choice question.

    Question number: {question_number}

    Focus: {focus}

    Make this question different from questions
    about other facts in the passage.

    Give exactly four different options and
    exactly one correct answer.

    Use this exact format:

    QUESTION: Write question here
    A) First option
    B) Second option
    C) Third option
    D) Fourth option
    ANSWER: A

    Passage:
    {passage}
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=4,
            do_sample=False
        )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return result.strip()


# ---------------------------------------
# QUIZ GENERATION
# ---------------------------------------

def generate_quiz(passage, tokenizer, model):

    focuses = [
        "Ask about the main concept or definition.",
        "Ask about a process, method or how something works.",
        "Ask about an important benefit, purpose or limitation."
    ]

    questions = []
    seen_questions = set()

    for i, focus in enumerate(focuses, start=1):

        result = generate_one_question(
            passage,
            tokenizer,
            model,
            i,
            focus
        )

        question_match = re.search(
            r"QUESTION:\s*(.+)",
            result,
            re.IGNORECASE
        )

        options = re.findall(
            r"(?m)^\s*([A-D])\)\s*(.+)$",
            result
        )

        answer_match = re.search(
            r"ANSWER:\s*([A-D])",
            result,
            re.IGNORECASE
        )

        if not question_match or len(options) != 4 or not answer_match:
            raise ValueError(
                f"Could not generate a valid Q{i}. "
                "Please try generating again."
            )

        question = question_match.group(1).strip()

        normalized = re.sub(
            r"[^a-z0-9]",
            "",
            question.lower()
        )

        if normalized in seen_questions:
            raise ValueError(
                "The model repeated a question. "
                "Please try generating again."
            )

        seen_questions.add(normalized)

        letters = [letter for letter, _ in options]

        if letters != ["A", "B", "C", "D"]:
            raise ValueError(
                f"Q{i} does not contain four correctly labelled options."
            )

        option_texts = [value.strip() for _, value in options]

        if len(set(x.lower() for x in option_texts)) != 4:
            raise ValueError(
                f"Q{i} contains duplicate options."
            )

        answer = answer_match.group(1).upper()

        questions.append({
            "number": i,
            "question": question,
            "options": option_texts,
            "answer": answer
        })

    return questions


# ---------------------------------------
# MAIN PROCESSING
# ---------------------------------------

def process_passage(passage):

    if not passage.strip():

        st.warning("Please enter an educational passage.")
        return

    word_count = len(passage.split())

    if word_count < 150 or word_count > 300:

        st.error(
            f"Your passage contains {word_count} words. "
            "Please enter between 150 and 300 words."
        )

        return

    try:

        with st.spinner("Loading AI model..."):

            tokenizer, model = load_model()

        with st.spinner(
            "Generating summary and quiz questions..."
        ):

            start_time = time.time()

            summary = generate_summary(
                passage,
                tokenizer,
                model
            )

            quiz = generate_quiz(
                passage,
                tokenizer,
                model
            )

            inference_time = round(
                time.time() - start_time,
                2
            )

        # SUMMARY OUTPUT

        st.success("Learning materials generated!")

        st.markdown("---")

        st.header("📖 Simple Summary")

        st.write(summary)

        # QUIZ OUTPUT

        st.markdown("---")

        st.header("📝 Multiple-Choice Questions")

        for q in quiz:

            st.subheader(
                f"Q{q['number']}: {q['question']}"
            )

            for letter, option in zip(
                ["A", "B", "C", "D"],
                q["options"]
            ):

                st.write(f"{letter}) {option}")

            st.success(
                f"Correct Answer: {q['answer']}"
            )

        # PERFORMANCE

        st.markdown("---")

        st.header("⚙️ Performance Information")

        st.write("**Model:**", MODEL_NAME)

        st.write("**Execution:** Local PyTorch inference")

        st.write("**Input words:**", word_count)

        st.write(
            "**Inference time:**",
            f"{inference_time} seconds"
        )

        st.write("**Cloud AI API calls:** 0")

    except Exception as e:

        st.error(f"Error: {str(e)}")


# ---------------------------------------
# USER INPUT
# ---------------------------------------

passage = st.text_area(
    "📖 Enter Educational Passage",
    height=250,
    placeholder="Paste your 150–300 word passage here..."
)

if st.button(
    "🚀 Generate Learning Materials",
    type="primary"
):

    process_passage(passage)


# ---------------------------------------
# FOOTER
# ---------------------------------------

st.markdown("---")

st.caption(
    "AI for Inclusive Education | "
    "Offline Smart Learning Assistant"
)
