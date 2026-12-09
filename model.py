import os
import re
import time
import torch
import psutil

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "google/flan-t5-base"

OFFLINE_MODE = os.getenv("OFFLINE_MODE", "0") == "1"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    print("Loading FLAN-T5 Base...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=OFFLINE_MODE
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        local_files_only=OFFLINE_MODE
    )

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")

    return tokenizer, model


# ==========================================
# TEXT GENERATION
# ==========================================

def generate_text(
    tokenizer,
    model,
    prompt,
    max_new_tokens=180,
    min_new_tokens=0
):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=4,
            do_sample=False,
            length_penalty=1.2,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return result.strip()


# ==========================================
# SUMMARY GENERATION
# ==========================================

def generate_summary(tokenizer, model, passage):

    prompt = f"""
    Write a detailed and easy-to-understand summary
    of the educational passage below.

    Instructions:
    - Write approximately 80 to 100 words.
    - Write 5 to 7 complete sentences.
    - Explain all the important concepts.
    - Include the main stages and their explanations.
    - Use simple English suitable for school students.
    - Do not copy only the first sentence.
    - Do not add facts outside the passage.

    Passage:
    {passage}

    Detailed Summary:
    """

    summary = generate_text(
        tokenizer,
        model,
        prompt,
        max_new_tokens=180,
        min_new_tokens=45
    )

    return summary


# ==========================================
# FLEXIBLE MCQ PARSER
# ==========================================

def parse_question(output):

    # Remove markdown formatting and extra spaces.
    output = output.replace("**", "")
    output = output.replace("__", "")

    lines = [
        line.strip()
        for line in output.splitlines()
        if line.strip()
    ]

    question = ""
    options = {}
    answer = None

    for line in lines:

        # Extract question.
        if re.match(
            r"^(question|q)\s*\d*\s*[:.)-]",
            line,
            re.IGNORECASE
        ):

            question = re.sub(
                r"^(question|q)\s*\d*\s*[:.)-]\s*",
                "",
                line,
                flags=re.IGNORECASE
            ).strip()

            continue

        # Extract A, B, C, D options.
        option_match = re.match(
            r"^([ABCD])\s*[\):.\-]\s*(.+)$",
            line,
            re.IGNORECASE
        )

        if option_match:

            key = option_match.group(1).upper()

            value = option_match.group(2).strip()

            options[key] = value

            continue

        # Extract correct answer.
        answer_match = re.search(
            r"(?:correct\s+answer|correct\s+option|answer)"
            r"\s*(?:is|:|=|-)?\s*[\(\[]?([ABCD])[\)\]]?\b",
            line,
            re.IGNORECASE
        )

        if answer_match:

            answer = answer_match.group(1).upper()

            continue

        # Sometimes the model writes the question
        # without a Question: heading.
        if not question and not re.match(
            r"^[ABCD]\s*[\):.\-]",
            line,
            re.IGNORECASE
        ):

            question = re.sub(
                r"^\d+[\).]\s*",
                "",
                line
            ).strip()

    # Validate question and options.
    if not question:
        return None

    if not all(key in options for key in ["A", "B", "C", "D"]):
        return None

    option_values = [
        options["A"].lower(),
        options["B"].lower(),
        options["C"].lower(),
        options["D"].lower()
    ]

    if len(set(option_values)) != 4:
        return None

    if answer not in ["A", "B", "C", "D"]:
        return None

    return {
        "question": question,
        "A": options["A"],
        "B": options["B"],
        "C": options["C"],
        "D": options["D"],
        "answer": answer
    }


# ==========================================
# GENERATE ONE MCQ
# ==========================================

def generate_one_question(
    tokenizer,
    model,
    passage,
    question_number
):

    prompt = f"""
    Create one original multiple choice question
    about an important fact in this educational passage.

    Question number: {question_number}

    The question must be relevant to the passage.

    Give exactly four different options.
    Only one option must be correct.

    IMPORTANT:
    Follow this exact format.
    Do not write any introduction or explanation.

    Question: Write the question here
    A) First option
    B) Second option
    C) Third option
    D) Fourth option
    Correct Answer: A

    Educational passage:
    {passage}
    """

    for attempt in range(3):

        output = generate_text(
            tokenizer,
            model,
            prompt,
            max_new_tokens=180
        )

        parsed = parse_question(output)

        if parsed is not None:
            return parsed

        # Give the model a simpler formatting instruction.
        prompt = f"""
        Create one multiple choice question from this passage.

        Return exactly these six lines:

        Question: ...
        A) ...
        B) ...
        C) ...
        D) ...
        Correct Answer: A

        Use four different options.
        Give only one correct answer.
        Do not add explanations.

        Passage:
        {passage}
        """

    return None


# ==========================================
# GENERATE THREE QUIZ QUESTIONS
# ==========================================

def generate_quiz(tokenizer, model, passage):

    questions = []

    for number in range(1, 4):

        question = generate_one_question(
            tokenizer,
            model,
            passage,
            number
        )

        if question is not None:
            questions.append(question)

    return questions


# ==========================================
# MEMORY MEASUREMENT
# ==========================================

def get_memory_usage():

    process = psutil.Process(os.getpid())

    memory = process.memory_info().rss / (1024 * 1024)

    return round(memory, 2)


# ==========================================
# MODEL SIZE
# ==========================================

def get_model_size():

    cache_path = os.path.expanduser(
        "~/.cache/huggingface/hub"
    )

    if not os.path.exists(cache_path):
        return "Not available"

    total_bytes = 0

    model_folder = MODEL_NAME.replace("/", "--")

    for root, dirs, files in os.walk(cache_path):

        if model_folder not in root:
            continue

        for file in files:

            if file.endswith((".safetensors", ".bin")):

                path = os.path.join(root, file)

                total_bytes += os.path.getsize(path)

    if total_bytes == 0:
        return "Not available"

    return f"{total_bytes / (1024 ** 3):.2f} GB"


# ==========================================
# COMPLETE LEARNING CONTENT GENERATION
# ==========================================

def generate_learning_content(tokenizer, model, passage):

    start_time = time.time()

    memory_before = get_memory_usage()

    # Generate summary.
    summary = generate_summary(
        tokenizer,
        model,
        passage
    )

    # Generate quiz.
    quiz = generate_quiz(
        tokenizer,
        model,
        passage
    )

    end_time = time.time()

    memory_after = get_memory_usage()

    return {

        "summary": summary,

        "quiz": quiz,

        "inference_time": round(
            end_time - start_time,
            2
        ),

        "memory_before": memory_before,

        "memory_after": memory_after,

        "memory_used": round(
            max(0, memory_after - memory_before),
            2
        ),

        "model_name": MODEL_NAME,

        "device": DEVICE,

        "model_size": get_model_size()

    }
