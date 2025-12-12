import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- CONFIGURATION ---
MODEL_PATH = os.environ.get("MERGE_OUTPUT_DIR", "./merged_model")
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model from {MODEL_PATH} on {device}...")

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load Model (using 4-bit quantization for speed/low memory)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    # Remove load_in_4bit=True if you have a large GPU (A100/A10),
    # keep it for Colab/Consumer GPUs.
    load_in_4bit=True,
)


def generate_response(prompt_text):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt_text},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
    )
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]


# --- TEST SET ---
print("\n=== STARTING EVALUATION ===\n")

# Test 1: Math Reasoning (From GSM8K)
math_prompt = (
    "Janet has 5 times as many marbles as Arnold. "
    "If Arnold has 12 marbles, how many marbles do they have together? "
    "Think step by step."
)
print(f"--- MATH TEST ---\nPrompt: {math_prompt}")
response = generate_response(math_prompt)
print(f"Merged Model Answer:\n{response}\n")

# Test 2: Creative/Chat Capability
chat_prompt = "Write a short, professional email to my boss asking for a deadline extension on the 'Alpha' project."
print(f"--- CHAT TEST ---\nPrompt: {chat_prompt}")
response = generate_response(chat_prompt)
print(f"Merged Model Answer:\n{response}\n")

print("=== EVALUATION COMPLETE ===")