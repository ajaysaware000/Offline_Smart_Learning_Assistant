import streamlit as st
import torch
import re
import time

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Offline Smart Learning Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Offline Smart Learning Assistant")

st.write(
    "Enter an educational passage to generate a simple summary "
    "and multiple-choice quiz questions."
)

st.info(
    "This prototype uses the FLAN-T5-base model for text generation. "
    "The model runs locally after it has been downloaded."
)


# --------------------------------------------------
# 2. LOAD THE MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading AI model... Please wait.")
def load_model():

    model_name = "google/flan-t5-base"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    generator = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1
    )

    return generator


# --------------------------------------------------
# 3. GENERATE SUMMARY
# --------------------------------------------------

def generate_summary(generator, passage):

    prompt = f"""
    Write a simple and clear educational summary of the passage.
    Include its most important facts.
    Use easy English.
    Do not add information that is not in the passage.

    Passage:
    {passage}

    Summary:
    """

    result = generator(
        prompt,
        max_new_tokens=180,
        num_beams=4,
        do_sample=False,
        repetition_penalty=1.2
    )

    return result[0]["generated_text"].strip()


# --------------------------------------------------
# 4. GENERATE ONE MCQ
# --------------------------------------------------

def generate_one_question(generator, passage, focus):

    prompt = f"""
    Create exactly ONE educational multiple-choice question
    using only the passage below.

    The question must focus on: {focus}

    Make the question different from questions about other topics.

    Follow this exact format:

    QUESTION: Write the question here
    A) First option
    B) Second option
    C) Third option
    D) Fourth option
    ANSWER: A

    Rules:
    - Give exactly four options.
    - Only one option must be correct.
    - The other options must be incorrect but reasonable.
    - ANSWER must contain only A, B, C or D.
    - Do not add an explanation.
    - Do not add any text before or after this format.

    PASSAGE:
    {passage}
    """

    result = generator(
        prompt,
        max_new_tokens=180,
        num_beams=4,
        do_sample=False,
        repetition_penalty=1.2
    )

    return result[0]["generated_text"].strip()


# --------------------------------------------------
# 5. PARSE AND VALIDATE MCQ
# --------------------------------------------------

def parse_question(text):

    question_match = re.search(
        r"QUESTION\s*:\s*(.+)",
        text,
        re.IGNORECASE
    )

    option_matches = {}

    for letter in ["A", "B", "C", "D"]:

        match = re.search(
            rf"^\s*{letter}\s*[\)\.\:\-]\s*(.+)$",
            text,
            re.IGNORECASE | re.MULTILINE
        )

        if match:
            option_matches[letter] = match.group(1).strip()

    answer_match = re.search(
        r"(?:CORRECT\s*)?ANSWER\s*:\s*([A-D])\b",
        text,
        re.IGNORECASE
    )

    if not question_match or len(option_matches) != 4 or not answer_match:
        return None

    question = question_match.group(1).strip()
    answer = answer_match.group(1).upper()

    if not question or any(not option_matches[x] for x in "ABCD"):
        return None

    # Check that all four options are different
    normalized_options = [
        option_matches[x].lower().strip()
        for x in "ABCD"
    ]

    if len(set(normalized_options)) != 4:
        return None

    return {
        "question": question,
        "options": option_matches,
        "answer": answer
    }


# --------------------------------------------------
# 6. GENERATE THREE DIFFERENT QUESTIONS
# --------------------------------------------------

def generate_quiz(generator, passage):

    focus_topics = [
        "the main idea or definition",
        "an important process, feature or fact",
        "an advantage, application or limitation"
    ]

    questions = []
    seen_questions = set()

    for focus in focus_topics:

        raw_output = generate_one_question(
            generator,
            passage,
            focus
        )

        question_data = parse_question(raw_output)

        if question_data is None:
            raise ValueError(
                "The AI did not return a valid MCQ format. "
                "Please try again."
            )

        normalized = re.sub(
            r"[^a-z0-9]",
            "",
            question_data["question"].lower()
        )

        if normalized in seen_questions:
            raise ValueError(
                "The AI generated a repeated question. "
                "Please click Generate Again."
            )

        seen_questions.add(normalized)
        questions.append(question_data)

    return questions


# --------------------------------------------------
# 7. PROCESS THE PASSAGE
# --------------------------------------------------

def process_passage(passage):

    word_count = len(passage.split())

    if word_count < 150 or word_count > 300:
        st.warning(
            f"Your passage contains {word_count} words. "
            "Please enter a passage between 150 and 300 words."
        )
        return

    try:

        start_time = time.time()

        generator = load_model()

        with st.spinner("Generating your summary and quiz..."):

            summary = generate_summary(generator, passage)

            quiz = generate_quiz(generator, passage)

        end_time = time.time()

        processing_time = end_time - start_time

        # Display summary
        st.subheader("📖 Simple Summary")
        st.write(summary)

        # Display quiz
        st.subheader("📝 Multiple-Choice Questions")

        for index, question in enumerate(quiz, start=1):

            st.markdown(
                f"**Q{index}: {question['question']}**"
            )

            for letter in ["A", "B", "C", "D"]:

                st.write(
                    f"{letter}) {question['options'][letter]}"
                )

            st.success(
                f"Correct Answer: {question['answer']}"
            )

            st.divider()

        # Display performance
        st.subheader("⚙️ Performance Information")

        st.write(f"**Model:** google/flan-t5-base")
        st.write(f"**Passage word count:** {word_count}")
        st.write(f"**Processing time:** {processing_time:.2f} seconds")
        st.write("**Device:** CPU")

    except Exception as error:

        st.error(f"Something went wrong: {error}")

        st.info(
            "Please try again. If the issue continues, "
            "check the application logs."
        )


# --------------------------------------------------
# 8. PASSAGE INPUT
# --------------------------------------------------

st.subheader("Enter Your Educational Passage")

passage = st.text_area(
    "Paste your passage here (150–300 words):",
    height=250,
    placeholder="Enter your educational passage..."
)

if passage.strip():

    st.caption(
        f"Word count: {len(passage.split())} / 150–300 words"
    )


# --------------------------------------------------
# 9. GENERATE BUTTON
# --------------------------------------------------

if st.button("🚀 Generate Summary and Quiz", type="primary"):

    if not passage.strip():

        st.warning("Please enter an educational passage.")

    else:

        process_passage(passage)
