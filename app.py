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
    color: gray;
    font-size: 17px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# APPLICATION HEADER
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
    "This application uses a locally running AI model "
    "to generate educational summaries and quiz questions."
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource(show_spinner="Loading AI model...")
def get_ai_model():

    tokenizer, model = load_model()

    return tokenizer, model


# ==========================================
# SAMPLE EDUCATIONAL PASSAGE
# ==========================================

sample_passage = """
The water cycle is the continuous movement of water
between the Earth's surface and the atmosphere.
It is an important natural process that supports life
on our planet.

The water cycle has four main stages: evaporation,
condensation, precipitation and collection.

During evaporation, the Sun heats water in oceans,
rivers and lakes. This heat changes liquid water into
water vapour, which rises into the atmosphere.

During condensation, water vapour cools and changes
into tiny water droplets. These droplets come together
to form clouds.

Precipitation occurs when water falls from clouds
to the Earth's surface as rain, snow or hail.
After precipitation, water collects in rivers, lakes,
oceans and underground.

The collected water can again be heated by the Sun,
and the cycle continues.

The water cycle is essential because it provides
freshwater for plants, animals and humans. It also
supports agriculture, ecosystems and environmental
balance.
"""


# ==========================================
# PASSAGE INPUT
# ==========================================

st.subheader("📝 Enter Your Educational Passage")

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

word_count = len(passage.split())

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Total Words",
        word_count
    )

with col2:
    if 150 <= word_count <= 300:
        st.success("Passage length is valid!")
    else:
        st.warning("Please enter 150–300 words.")


st.divider()


# ==========================================
# GENERATE BUTTON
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
            "Your passage must contain between 150 and 300 words."
        )

    else:

        try:

            # Load local AI model
            tokenizer, model = get_ai_model()

            with st.spinner(
                "AI is generating your summary and quiz questions..."
            ):

                results = generate_learning_content(
                    tokenizer,
                    model,
                    passage
                )

            st.session_state["results"] = results

            st.success(
                "Learning materials generated successfully!"
            )

        except Exception as e:

            st.error("Something went wrong while generating content.")

            st.exception(e)


# ==========================================
# DISPLAY GENERATED RESULTS
# ==========================================

if "results" in st.session_state:

    results = st.session_state["results"]

    st.divider()

    # SUMMARY
    st.header("📖 Simple Summary")

    st.write(results["summary"])


    # QUIZ QUESTIONS
    st.divider()

    st.header("📝 Multiple-Choice Questions")

    if len(results["quiz"]) >= 3:

        for index, question in enumerate(
            results["quiz"],
            start=1
        ):

            st.markdown(
                f"### Q{index}: {question['question']}"
            )

            st.write(f"**A)** {question['A']}")
            st.write(f"**B)** {question['B']}")
            st.write(f"**C)** {question['C']}")
            st.write(f"**D)** {question['D']}")

            with st.expander("Show Correct Answer"):

                correct = question["answer"]

                st.success(
                    f"Correct Answer: {correct}) "
                    f"{question[correct]}"
                )

    else:

        st.warning(
            f"Only {len(results['quiz'])} valid questions "
            "were generated. Please generate again."
        )


    # PERFORMANCE INFORMATION
    st.divider()

    st.header("⚙️ Performance Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Inference Time",
            f"{results['inference_time']} seconds"
        )

    with col2:
        st.metric(
            "RAM Increase",
            f"{results['memory_used']} MB"
        )

    with col3:
        st.metric(
            "Device",
            results["device"].upper()
        )

    st.write("**AI Model:**", results["model_name"])

    st.write("**Model Size:**", results["model_size"])

    st.write(
        "**RAM Before Generation:**",
        f"{results['memory_before']} MB"
    )

    st.write(
        "**RAM After Generation:**",
        f"{results['memory_after']} MB"
    )


    # DOWNLOAD SUMMARY AND QUIZ
    st.divider()

    st.subheader("📥 Download Learning Materials")

    download_text = "OFFLINE SMART LEARNING ASSISTANT\n\n"

    download_text += "SIMPLE SUMMARY\n\n"

    download_text += results["summary"] + "\n\n"

    download_text += "MULTIPLE-CHOICE QUESTIONS\n\n"

    for index, question in enumerate(
        results["quiz"],
        start=1
    ):

        download_text += f"Q{index}: {question['question']}\n"

        download_text += f"A) {question['A']}\n"
        download_text += f"B) {question['B']}\n"
        download_text += f"C) {question['C']}\n"
        download_text += f"D) {question['D']}\n"

        download_text += (
            f"Correct Answer: {question['answer']}\n\n"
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
    <div style="text-align:center;color:gray;">

    AI for Inclusive Education

    <br>

    Offline Smart Learning Assistant

    <br>

    Built using Python, Streamlit and FLAN-T5

    </div>
    """,
    unsafe_allow_html=True
)
