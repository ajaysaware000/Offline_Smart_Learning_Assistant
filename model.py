
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"

@torch.inference_mode()
def load_model():
    """Load the FLAN-T5 model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    return tokenizer, model, device


@torch.inference_mode()
def generate_summary(text, tokenizer, model, device):
    """Generate a simple, detailed summary."""

    prompt = (
        "Summarize the following educational passage for a student. "
        "Write a clear and detailed summary in approximately 80 to 100 words. "
        "Include the main ideas and important facts. Use simple English.\n\n"
        f"Passage:\n{text}\n\n"
        "Summary:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    output = model.generate(
        **inputs,
        max_new_tokens=150,
        min_new_tokens=45,
        num_beams=4,
        do_sample=False,
        no_repeat_ngram_size=3,
        repetition_penalty=1.5,
        early_stopping=True
    )

    summary = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return summary.strip()
