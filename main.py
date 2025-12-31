import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = r"C:\Users\Shrijan\AI\Qwen2.5-0.5B-Instruct"  # Local path to model
MEMORY_FILE = "memory/chat_history.json"
MAX_INPUT_TOKENS = 1024
MIN_OUTPUT_TOKENS = 50
MAX_OUTPUT_TOKENS = 150

# Make memory folder if it doesn't exist
os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)

# -------------------------------
# LOAD OR INITIALIZE MEMORY
# -------------------------------
if os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        chat_history = json.load(f)
else:
    chat_history = []

# -------------------------------
# SYSTEM PROMPT
# -------------------------------
SYSTEM_PROMPT = (
    "You are a friendly personal AI assistant. "
    "You remember past interactions provided in memory. "
    "You speak naturally, like a human. "
    "Do not mention that you are an AI model."
)

# -------------------------------
# LOAD MODEL
# -------------------------------
print("Loading model... (CPU, may take some time)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32  # CPU-friendly
)
model.eval()

# Limit CPU threads to prevent system lag
torch.set_num_threads(6)

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def build_prompt(chat_history, user_input):
    """
    Construct the model input from system prompt, chat history, and new user input
    """
    prompt = SYSTEM_PROMPT + "\n\n"
    
    # Include last 10 messages for context
    recent_history = chat_history[-10:]
    for msg in recent_history:
        role = msg["role"].capitalize()
        prompt += f"{role}: {msg['content']}\n"
    
    prompt += f"User: {user_input}\nAssistant:"
    return prompt

def save_memory(chat_history):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chat_history, f, indent=2, ensure_ascii=False)

def clean_response(response):
    """Remove excessive repeated characters"""
    cleaned = ''.join([c for i, c in enumerate(response) if i == 0 or c != response[i-1]])
    return cleaned.strip()

# -------------------------------
# MAIN CHAT LOOP
# -------------------------------
print("Personal Assistant ready! Type 'exit' to quit.\n")
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["exit", "quit"]:
        break

    # Build prompt
    prompt_text = build_prompt(chat_history, user_input)

    # Tokenize input
    inputs = tokenizer(prompt_text, return_tensors="pt")

    # Dynamic max tokens based on input length
    user_len = len(user_input.split())
    max_output = min(MAX_OUTPUT_TOKENS, max(MIN_OUTPUT_TOKENS, user_len * 2))

    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_output,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode and clean
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    response = clean_response(response)

    print(f"Assistant: {response}\n")

    # Save conversation to memory
    chat_history.append({"role": "user", "content": user_input})
    chat_history.append({"role": "assistant", "content": response})
    save_memory(chat_history)
