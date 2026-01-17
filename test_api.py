import requests
import json
import time

BASE_URL = "http://localhost:8900"

def dot_product(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def get_embeddings(texts):
    payload = {"inputs": texts, "use_cache": False}
    start_time = time.time()
    response = requests.post(f"{BASE_URL}/embed", json=payload)
    end_time = time.time()
    return response.json().get("embeddings", []), end_time - start_time

def run_test():
    query = "The weather is lovely today"
    targets = [
        "It is a beautiful sunny day",
        "The climate is very nice right now",
        "I am eating a delicious apple",
        "The oven is very hot"
    ]
    
    all_texts = [query] + targets
    embeddings, duration = get_embeddings(all_texts)
    
    query_vec = embeddings[0]
    target_vecs = embeddings[1:]
    
    print(f"Query: {query}")
    print(f"Time taken: {duration:.4f} seconds\n")
    for text, vec in zip(targets, target_vecs):
        score = dot_product(query_vec, vec)
        print(f"Score: {score:.4f} | {text}")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        print(f"Error: {e}")
