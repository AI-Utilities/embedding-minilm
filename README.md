# MiniLM Embedding Service

A lightweight embedding service using the `all-MiniLM-L12-v2` model.

## Features
- Fast sentence embeddings (384-dimensional)
- LRU caching for repeat queries
- Optimized for CPU usage

## Usage
1. Build: `docker build -t embedding-minilm .`
2. Run: `docker run -p 8900:8000 embedding-minilm`
3. API: `POST /embed` with `{"inputs": ["your text here"]}` 

## Cleanup
1. Stop and remove container: `docker ps -aq --filter ancestor=embedding-minilm | xargs -r docker rm -f`
2. Remove image: `docker rmi embedding-minilm`
