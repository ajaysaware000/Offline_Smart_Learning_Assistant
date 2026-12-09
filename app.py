
import streamlit as st
import re
import random
import time
import psutil

from model import load_model, generate_summary


# ----------------------------------
# PAGE SETTINGS
# ----------------------------------

st.set_page_config(
    page_title="Offline Smart Learning Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Offline Smart Learning Assistant")

st.write(
    "Enter an educational passage of 150–300 words. "
    "The application will generate a simple summary and "
    "multiple-choice questions."
)


# ----------------------------------
# LOAD MODEL
# ----------------------------------

@st.cache_resource
def get_model():
    return load_model()


# ----------------------------------
# WORD COUNT
# ----------------------------------

def count_words(text):
    return len(text.split())


# ----------------------------------
# CREATE MCQ QUESTIONS
# ----------------------------------

STOP_WORDS = {
    "about", "above", "after", "again", "also", "among",
    "because", "before", "being", "between", "could",
    "does", "during", "each", "from", "have", "having",
    "into", "more", "most", "other", "over", "same",
    "should", "some", "such", "than", "that", "their",
    "them", "there", "these", "they", "this", "those",
    "through", "under", "until", "very", "what", "when",
    "where", "which", "while", "with", "would", "your",
    "were", "been", "being", "will", "then", "also",
    "many", "much", "make", "made", "like", "used",
    "uses", "using", "important", "known", "called",
    "between", "every", "often", "however", "another",
    "without", "within", "first", "second", "third",
    "people", "things", "their", "itself", "it", "its",
    "and", "the", "for", "are", "was", "is", "can",
    "has", "had", "not", "but", "you", "our", "they"
}


def get_content_words(text):
    """Get useful words from the passage."""

    words = re.findall(r"\b[A-Za-z][A-Za-z'-]*\b", text)

    result = []

    for word in words:
        clean_word = word.strip("'-")
        lower_word = clean_word.lower()

        if (
            len(clean_word) >= 5
            and lower_word not in STOP_WORDS
            and lower_word not in [w.lower() for w in result]
        ):
            result.append(clean_word)

    return result


def create_mcqs(passage, number_of_questions=3):
    """
    Create passage-based fill-in-the-blank MCQs.
    Each question has exactly four options.
    """

    sentences = re.split(r"(?<=[.!?])\s+", passage.strip())

    all_words = get_content_words(passage)

    if len(all_words) < 4:
        return []

    questions = []
    used_answers = set()

    # Prefer sentences that contain useful words.
    random_generator = random.Random(42)
    random_generator.shuffle(sentences)

    for sentence in sentences:

        if len(questions) >= number_of_questions:
            break

        sentence_words = re.findall(
            r"\b[A-Za-z][A-Za-z'-]*\b",
            sentence
        )

        candidates = [
            word for word in sentence_words
            if len(word) >= 5
            and word.lower() not in STOP_WORDS
            and word.lower() not in used_answers
        ]

        if not candidates:
            continue

        # Select a meaningful content word.
        answer = max(candidates, key=len)

        used_answers.add(answer.lower())

        # Remove the selected answer from the sentence.
        pattern = re.compile(
            r"\b" + re.escape(answer) + r"\b",
            re.IGNORECASE
        )

        blank_sentence = pattern.sub("________", sentence, count=1)

        # Select three different distractors from the passage.
        distractors = [
            word for word in all_words
            if word.lower() != answer.lower()
            and word.lower() not in used_answers
        ]

        # Prefer words with a similar length.
        similar_words = [
            word for word in distractors
            if abs(len(word) - len(answer)) <= 4
        ]

        if len(similar_words) >= 3:
            distractors = similar_words

        # Remove duplicate distractors.
        unique_distractors = []
        seen = {answer.lower()}

        for word in distractors:
            if word.lower() not in seen:
                unique_distractors.append(word)
                seen.add(word.lower())

        if len(unique_distractors) < 3:
            continue

        selected_distractors = random_generator.sample(
            unique_distractors, 3
        )

        options = selected_distractors + [answer]
        random_generator.shuffle(options)

        option_labels = ["A", "B", "C", "D"]

        option_dict = {
            option_labels[i]: options[i]
            for i in range(4)
        }

        correct_label = next(
            label for label, value in option_dict.items()
            if value.lower() == answer.lower()
        )

        questions.append({
            "question": (
                "According to the passage, complete the statement:\n"
                + blank_sentence
            ),
            "options": option_dict,
            "answer": correct_label
        })

    return questions


# ----------------------------------
# INPUT PASSAGE
# ----------------------------------

sample_passage = """The water cycle is the continuous movement of water between the Earth's surface and the atmosphere. It is an important natural process that helps maintain life on Earth. The water cycle has four main stages: evaporation, condensation, precipitation, and collection.

During evaporation, the Sun heats water in oceans, rivers, and lakes. The water changes into water vapour and rises into the atmosphere. During condensation, water vapour cools and changes into tiny water droplets. These droplets come together and form clouds.

Precipitation occurs when water falls from clouds to the Earth's surface. It may fall as rain, snow, sleet, or hail. After precipitation, water collects in rivers, lakes, oceans, and underground. This stage is called collection.

The water cycle repeats continuously. It helps provide fresh water for drinking, farming, and other human activities. It also supports plants, animals, and ecosystems. Without the water cycle, life on Earth would be very difficult. The Sun provides the energy needed to keep this natural process moving."""


passage = st.text_area(
    "📖 Enter your educational passage:",
    value="",
    placeholder="Paste your educational passage here (150–300 words)...",
    height=250
)

word_count = count_words(passage)

st.write(f"**Word count: {word_count}**")

if word_count < 150 or word_count > 300:
    st.warning("Please enter a passage containing 150–300 words.")


# ----------------------------------
# GENERATE BUTTON
# ----------------------------------

if st.button("🚀 Generate Summary and MCQs", type="primary"):

    if not passage.strip():
        st.error("Please enter an educational passage.")

    elif word_count < 150 or word_count > 300:
        st.error("Your passage must contain 150–300 words.")

    else:
        try:
            with st.spinner("Loading AI model and generating content..."):

                process = psutil.Process()
                memory_before = (
                    process.memory_info().rss / (1024 * 1024)
                )

                start_time = time.time()

                # Load AI model.
                tokenizer, model, device = get_model()

                # Generate AI summary.
                summary = generate_summary(
                    passage,
                    tokenizer,
                    model,
                    device
                )

                # Generate passage-based MCQs.
                quiz = create_mcqs(
                    passage,
                    number_of_questions=5
                )

                end_time = time.time()

                memory_after = (
                    process.memory_info().rss / (1024 * 1024)
                )

                inference_time = end_time - start_time

            # ----------------------------------
            # SUMMARY OUTPUT
            # ----------------------------------

            st.success("Content generated successfully!")

            st.subheader("📖 Simple Summary")
            st.write(summary)

            # ----------------------------------
            # QUIZ OUTPUT
            # ----------------------------------

            st.subheader("📝 Multiple-Choice Questions")

            if len(quiz) >= 3:

                for index, question in enumerate(quiz, start=1):

                    st.markdown(
                        f"**Q{index}: {question['question']}**"
                    )

                    for label, option in question["options"].items():
                        st.write(f"{label}) {option}")

                    st.success(
                        f"Correct Answer: "
                        f"{question['answer']}"
                    )

                    st.divider()

            else:
                st.warning(
                    "The passage did not contain enough suitable "
                    "words to create three questions. Try another "
                    "educational passage."
                )

            # ----------------------------------
            # PERFORMANCE INFORMATION
            # ----------------------------------

            st.subheader("⚙️ Performance Information")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Inference Time",
                    f"{inference_time:.2f} seconds"
                )

                st.metric(
                    "Memory Before",
                    f"{memory_before:.2f} MB"
                )

            with col2:
                st.metric(
                    "Memory After",
                    f"{memory_after:.2f} MB"
                )

                st.metric(
                    "Memory Increase",
                    f"{memory_after - memory_before:.2f} MB"
                )

            st.write(f"**AI Model:** google/flan-t5-base")
            st.write(f"**Device:** {device.upper()}")
            st.write(f"**Generated MCQs:** {len(quiz)}")

            # ----------------------------------
            # DOWNLOAD OUTPUT
            # ----------------------------------

            output_text = "SIMPLE SUMMARY\n\n"
            output_text += summary + "\n\n"
            output_text += "MULTIPLE-CHOICE QUESTIONS\n\n"

            for index, question in enumerate(quiz, start=1):

                output_text += (
                    f"Q{index}: {question['question']}\n"
                )

                for label, option in question["options"].items():
                    output_text += f"{label}) {option}\n"

                output_text += (
                    f"Correct Answer: {question['answer']}\n\n"
                )

            st.download_button(
                label="⬇️ Download Results",
                data=output_text,
                file_name="learning_assistant_results.txt",
                mime="text/plain"
            )

        except Exception as error:
            st.error(f"An error occurred: {error}")
            st.exception(error)


# ----------------------------------
# FOOTER
# ----------------------------------

st.divider()

st.caption(
    "Offline Smart Learning Assistant | "
    "AI-powered educational support"
)
