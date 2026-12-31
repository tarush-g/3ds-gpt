import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "models/mobilellm-q2"

# Load original tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    use_fast=False,
    local_files_only=True
)

# Load original model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    local_files_only=True
)

model.eval()

print("Model loaded successfully.")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Same prompt as the 3DS
prompt = "Question: What is the capital of France?\nAnswer:"

inputs = tokenizer(prompt, return_tensors="pt")

print("\nInput tokens:")
print(inputs.input_ids[0].tolist())

# Generate text
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        pad_token_id=2,
        eos_token_id=2
    )

print("\nOutput tokens:")
print(output[0].tolist())

print("\nGenerated text:")
print(tokenizer.decode(output[0], skip_special_tokens=True))