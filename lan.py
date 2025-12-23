# Install dependencies first:
# pip install transformers torch sentencepiece

import os
# Fix for OMP: Error #15 (duplicate OpenMP runtimes)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load grammar correction model (free & open-source)
model_name = "vennify/t5-base-grammar-correction"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def correct_sentence(text):
    # Prefix required for T5 grammar models
    input_text = "fix: " + text
    inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=5000, truncation=True)

    outputs = model.generate(
        inputs,
        max_length=5000,
        num_beams=4,        # better quality
        early_stopping=True
    )

    corrected = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return corrected

# ---- Example usage ----
while True:
    sentence = input("Enter a sentence (or 'quit' to exit): ")

    if sentence.lower() == "quit":
        break
    print("\n\n\nCorrected:", correct_sentence(sentence))
    print()
