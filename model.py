
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"



@torch.inference_mode()
def generate_summary(text, tokenizer, model, device):
    """Generate a simple, detailed summary."""

   prompt = f"""
    Read the educational passage carefully and write a simple summary.

    Instructions:
    1. Write exactly TWO paragraphs.
    2. Each paragraph should contain 4 to 5 sentences.
    3. Use easy English that students can understand.
    4. Include all important points from the passage.
    5. Do not copy the entire passage.
    6. Do not write a heading.
    7. Separate the two paragraphs with a blank line.

    Educational passage:
    {text}

    Two-paragraph summary:
    """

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
