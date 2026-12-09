import streamlit as st

from model import (
    load_model,
    generate_learning_content
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Offline Smart Learning Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    color: #2563eb;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #777777;
    font-size: 17px;
}

.stButton button {
    border-radius: 10px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">📚 Offline Smart Learning Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Learn Anywhere, Even Without Internet!</div>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    """
    This AI-powered learning assistant converts educational
    passages into simple summaries and multiple-choice
    questions using a locally loaded AI model.
    """
)


# ==========================================
# LOAD AI MODEL
# ==========================================

@st.cache_resource(show_spinner="Loading FLAN-T5 Base AI Model...")

def get_ai_model():

    tokenizer, model = load_model()

    return tokenizer, model


# ==========================================
# SAMPLE PASSAGE
# ==========================================

sample_passage = """
The water cycle is the continuous movement of water between
the Earth's surface and the atmosphere. It is an important
natural process that supports life on our planet. The water
cycle has four main stages: evaporation, condensation,
precipitation and collection.

During evaporation, the Sun heats water in oceans, rivers
and lakes. This heat changes liquid water into water vapour,
which rises into the atmosphere. During condensation, water
vapour cools and changes into tiny water droplets. These
droplets come together to form clouds.

Precipitation occurs when water falls from clouds to the
Earth's surface in the form of rain, snow or hail. After
precipitation, water collects in rivers, lakes, oceans and
underground. Some water also enters the soil and helps
plants grow.

The collected water is heated again by the Sun, and the
entire process continues. This makes the water cycle a
continuous natural process.

The water cycle is essential for all living organisms
because it provides fresh water for drinking, farming and
other daily activities. It also maintains environmental
balance, supports ecosystems and helps plants, animals
and humans survive. Without the water cycle, life on
Earth would be difficult.
"""


# ==========================================
# PASSAGE INPUT
# ==========================================

st.header("📝 Enter Your Educational Passage")

st.write(
    "Paste an educational passage containing approximately "
    "150–300 words."
)

passage = st.text_area(
    "Educational Passage",
    value=sample_passage,
    height=300,
    placeholder="Paste your educational passage here..."
)


# ==========================================
# WORD COUNT
# ==========================================

word_count = len(passage.split())

col1, col2 = st.columns(2)

with col1:

    st.metric(
        label="Total Words",
        value=word_count
    )

with col2:

    if 150 <= word_count <= 300:

        st.success("Passage length is valid!")

    else:

        st.warning(
            "Please enter between 150 and 300 words."
        )


st.divider()


# ==========================================
# GENERATE LEARNING MATERIALS
# ==========================================

if st.button(
    "🚀 Generate Learning Materials",
    use_container_width=True,
    type="primary"
):

    if not passage.strip():

        st.error("Please enter an educational passage.")

    elif not 150 <= word_count <= 300:

        st.error(
            "Passage must contain between 150 and 300 words."
        )

    else:

        try:

            # Load AI model
            tokenizer, model = get_ai_model()

            # Generate summary and quiz
            with st.spinner(
                "🤖 AI is preparing your learning materials. Please wait..."
            ):

                results = generate_learning_content(
                    tokenizer,
                    model,
                    passage
                )

            # Save results
            st.session_state["results"] = results

            st.success(
                "✅ Learning materials generated successfully!"
            )

        except Exception as error:

            st.error(
                "An error occurred while generating learning materials."
            )

            st.exception(error)


# ==========================================
# DISPLAY GENERATED RESULTS
# ==========================================

if "results" in st.session_state:

    results = st.session_state["results"]

    # --------------------------------------
    # SIMPLE SUMMARY
    # --------------------------------------

    st.divider()

    st.header("📖 Simple Summary")

    st.write(results["summary"])

    summary_words = len(results["summary"].split())

    st.caption(
        f"Summary word count: {summary_words}"
    )


    # --------------------------------------
    # MULTIPLE CHOICE QUESTIONS
    # --------------------------------------

    st.divider()

    st.header("📝 Multiple-Choice Questions")

    quiz = results["quiz"]

    if len(quiz) > 0:

        for index, question in enumerate(
            quiz,
            start=1
        ):

            st.markdown(
                f"### Q{index}: {question['question']}"
            )

            st.write(f"**A)** {question['A']}")

            st.write(f"**B)** {question['B']}")

            st.write(f"**C)** {question['C']}")

            st.write(f"**D)** {question['D']}")

            with st.expander("👁️ Show Correct Answer"):

                correct = question["answer"]

                st.success(
                    f"Correct Answer: {correct}) "
                    f"{question[correct]}"
                )

            st.write("")

    else:

        st.error(
            "No valid questions were generated. "
            "Please try generating again."
        )


    # --------------------------------------
    # QUIZ VALIDATION
    # --------------------------------------

    if len(quiz) >= 3:

        st.success(
            f"Successfully generated {len(quiz)} valid questions!"
        )

    else:

        st.warning(
            f"Only {len(quiz)} valid questions generated. "
            "The minimum requirement is 3. "
            "Please try again."
        )


    # --------------------------------------
    # PERFORMANCE INFORMATION
    # --------------------------------------

    st.divider()

    st.header("⚙️ Performance Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Inference Time",
            f"{results['inference_time']} sec"
        )

    with col2:

        st.metric(
            "RAM Increase",
            f"{results['memory_used']} MB"
        )

    with col3:

        st.metric(
            "Processing Device",
            results["device"].upper()
        )


    st.write(
        "**AI Model:**",
        results["model_name"]
    )

    st.write(
        "**Model Size:**",
        results["model_size"]
    )

    st.write(
        "**RAM Before Generation:**",
        f"{results['memory_before']} MB"
    )

    st.write(
        "**RAM After Generation:**",
        f"{results['memory_after']} MB"
    )


    # --------------------------------------
    # DOWNLOAD LEARNING MATERIALS
    # --------------------------------------

    st.divider()

    st.header("📥 Download Learning Materials")

    download_text = """
OFFLINE SMART LEARNING ASSISTANT

==================================

SIMPLE SUMMARY

==================================

"""

    download_text += results["summary"] + "\n\n"

    download_text += """
MULTIPLE-CHOICE QUESTIONS

==================================

"""

    for index, question in enumerate(
        quiz,
        start=1
    ):

        download_text += (
            f"Q{index}: {question['question']}\n"
        )

        download_text += f"A) {question['A']}\n"

        download_text += f"B) {question['B']}\n"

        download_text += f"C) {question['C']}\n"

        download_text += f"D) {question['D']}\n"

        correct = question["answer"]

        download_text += (
            f"Correct Answer: {correct}) "
            f"{question[correct]}\n\n"
        )


    # Add performance information

    download_text += """
PERFORMANCE INFORMATION

==================================

"""

    download_text += (
        f"Model: {results['model_name']}\n"
    )

    download_text += (
        f"Model Size: {results['model_size']}\n"
    )

    download_text += (
        f"Device: {results['device']}\n"
    )

    download_text += (
        f"Inference Time: {results['inference_time']} seconds\n"
    )

    download_text += (
        f"RAM Increase: {results['memory_used']} MB\n"
    )


    st.download_button(
        label="📥 Download Summary and Quiz",
        data=download_text,
        file_name="learning_materials.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

        <h4>AI for Inclusive Education</h4>

        Offline Smart Learning Assistant

        <br><br>

        Built using Python, Streamlit and FLAN-T5

    </div>
    """,
    unsafe_allow_html=True
)
