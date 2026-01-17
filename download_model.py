import os
import sys
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "sentence-transformers/all-MiniLM-L12-v2"
SAVE_DIR = "./model"

print(f"Downloading {MODEL_ID} to {SAVE_DIR}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.save_pretrained(SAVE_DIR)
model = AutoModel.from_pretrained(MODEL_ID)
model.save_pretrained(SAVE_DIR)
print("Download complete.")
