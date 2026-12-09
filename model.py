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

# Set OFFLINE_MODE=1 after downloading the model.
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "0") == "1"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# LOAD AI MODEL
# ==========================================

def load_model():

    print("Loading AI model...")
    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)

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
# GENERATE TEXT
# ==========================================

def generate_text(tokenizer, model, prompt, max_length=256):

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
            max_new_tokens=max_length,
            num_beams=4,
            do_sample=False,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3
        )

    result = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return result.strip()


# ==========================================
# GENERATE SIMPLE SUMMARY
# ==========================================

def generate_summary(tokenizer, model, passage):

    prompt = f"""
    Read the educational passage carefully.

    Write a simple and understandable summary
    for school students.

    Instructions:
    1. Use easy English.
    2. Include all important concepts.
    3. Keep the summary between 60 and 100 words.
    4. Do not add information that is not in the passage.

    Educational passage:
    {passage}

    Simple Summary:
    """

    summary = generate_text(
        tokenizer,
        model,
        prompt,
        max_length=150
    )

    return summary


# ==========================================
# PARSE ONE MCQ
# ==========================================

def parse_question(output):

    patterns = {
        "question": r"Question\s*:\s*(.*?)(?=\n|$)",
        "A": r"A\s*[\):]\s*(.*?)(?=\n|$)",
        "B": r"B\s*[\):]\s*(.*?)(?=\n|$)",
        "C": r"C\s*[\):]\s*(.*?)(?=\n|$)",
        "D": r"D\s*[\):]\s*(.*?)(?=\n|$)",
        "answer": r"(?:Correct\s+Answer|Answer)\s*:\s*([ABCD])\b"
    }

    result = {}

    for key, pattern in patterns.items():

        match = re.search(
            pattern,
            output,
            re.IGNORECASE
        )

        if not match:
            return None

        result[key] = match.group(1).strip()

    if not all(result[k] for k in ["question", "A", "B", "C", "D"]):
        return None

    result["answer"] = result["answer"].upper()

    # Ensure all four options are different.
    options = [
        result["A"].lower(),
        result["B"].lower(),
        result["C"].lower(),
        result["D"].lower()
    ]

    if len(set(options)) != 4:
        return None

    return result


# ==========================================
# GENERATE QUIZ QUESTIONS
# ==========================================

def generate_quiz(tokenizer, model, passage):

    questions = []

    for i in range(1, 4):

        prompt = f"""
        Create exactly ONE educational multiple-choice
        question based only on the passage below.

        This is question number {i} of 3.

        Requirements:
        - Ask about an important fact or concept.
        - Provide four different answer options.
        - Only one option must be correct.
        - Distractors must be plausible.
        - Do not repeat earlier question topics.

        Follow this exact format:

        Question: Write the question here
        A) First option
        B) Second option
        C) Third option
        D) Fourth option
        Correct Answer: A

        Passage:
        {passage}
        """

        question = None

        # Retry if the model produces an invalid format.
        for attempt in range(2):

            output = generate_text(
                tokenizer,
                model,
                prompt,
                max_length=160
            )

            question = parse_question(output)

            if question:
                break

            prompt += """
            IMPORTANT: Follow the exact output format.
            Include Question, A), B), C), D),
            and Correct Answer.
            """

        if question is None:
            continue

        questions.append(question)

    return questions


# ==========================================
# PERFORMANCE MEASUREMENT
# ==========================================

def get_memory_usage():

    process = psutil.Process(os.getpid())

    memory_mb = process.memory_info().rss / (1024 * 1024)

    return round(memory_mb, 2)


def get_model_size():

    total_bytes = 0

    for filename in os.listdir(
        os.path.expanduser("~/.cache/huggingface/hub")
    ) if os.path.exists(
        os.path.expanduser("~/.cache/huggingface/hub")
    ) else []:

        if MODEL_NAME.replace("/", "--") in filename:
            folder = os.path.join(
                os.path.expanduser("~/.cache/huggingface/hub"),
                filename
            )

            for root, dirs, files in os.walk(folder):
                for file in files:
                    if file.endswith(".safetensors") or file.endswith(".bin"):
                        total_bytes += os.path.getsize(
                            os.path.join(root, file)
                        )

    if total_bytes == 0:
        return "Check Hugging Face model cache"

    return f"{total_bytes / (1024 ** 3):.2f} GB"


# ==========================================
# COMPLETE GENERATION FUNCTION
# ==========================================

def generate_learning_content(tokenizer, model, passage):

    start_time = time.time()

    memory_before = get_memory_usage()

    summary = generate_summary(
        tokenizer,
        model,
        passage
    )

    quiz = generate_quiz(
        tokenizer,
        model,
        passage
    )

    end_time = time.time()

    memory_after = get_memory_usage()

    inference_time = round(
        end_time - start_time,
        2
    )

    return {
        "summary": summary,
        "quiz": quiz,
        "inference_time": inference_time,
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
