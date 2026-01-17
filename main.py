import os
import torch
from collections import OrderedDict
from fastapi import FastAPI, Header
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

MODEL_PATH = "./model"
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "10000"))

app = FastAPI()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModel.from_pretrained(MODEL_PATH)
item_cache = OrderedDict()

class EmbedRequest(BaseModel):
    inputs: list[str]
    use_cache: bool = True

@app.get("/")
async def root():
    return {
        "status": "online",
        "model": "all-MiniLM-L12-v2",
        "cache_enabled": ENABLE_CACHE,
        "cached_items": len(item_cache)
    }

@app.post("/embed")
async def embed(request: EmbedRequest, authorization: str = Header(None)):
    raw_inputs = [text.strip() for text in request.inputs]
    final_embeddings = [None] * len(raw_inputs)
    indices_to_compute = []
    texts_to_compute = []
    should_cache = ENABLE_CACHE and request.use_cache
    for i, text in enumerate(raw_inputs):
        if not text:
            continue
        if should_cache and text in item_cache:
            final_embeddings[i] = item_cache[text]
            item_cache.move_to_end(text)
        else:
            indices_to_compute.append(i)
            texts_to_compute.append(text)
    if texts_to_compute:
        inputs = tokenizer(texts_to_compute, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = torch.nn.functional.normalize(
                outputs.last_hidden_state.mean(dim=1), p=2, dim=1
            )
        computed_vectors = embeddings.tolist()
        for idx_in_batch, original_idx in enumerate(indices_to_compute):
            vector = computed_vectors[idx_in_batch]
            text_key = texts_to_compute[idx_in_batch]
            final_embeddings[original_idx] = vector
            if should_cache:
                item_cache[text_key] = vector
                if len(item_cache) > CACHE_MAX_SIZE:
                    item_cache.popitem(last=False)
    return {"embeddings": final_embeddings}
