import socket

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CACHE_DIR = "/home/jaehyun/.cache/huggingface/hub"

print("Node:", socket.gethostname())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("GPU is unavailable. Run this script through Slurm.")

print("GPU:", torch.cuda.get_device_name(0))

# 이미 다운로드한 모델만 사용
model_path = snapshot_download(
    repo_id=MODEL_ID,
    revision=REVISION,
    cache_dir=CACHE_DIR,
    local_files_only=True,
)

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
)

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
)
model = model.to("cuda")
model.eval()

print("Model device:", model.device)
print("Model dtype:", next(model.parameters()).dtype)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "한국어로 짧게 한 문장으로 인사해줘."},
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

new_tokens = outputs[0, inputs["input_ids"].shape[1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)

if not response.strip():
    raise RuntimeError("The model generated an empty response.")

print("\nResponse:")
print(response)
print(
    "\nPeak PyTorch GPU allocation:",
    f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB",
)
print("\nGPU inference: OK")