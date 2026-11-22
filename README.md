# BKMS1 Project 3: Semantic Operators

## Installation

```bash
# Python environment
conda create -n semop --override-channels -c conda-forge python=3.11 -y
conda activate semop
pip install -r requirements.txt

# Ollama (local LLM server)
curl -fsSL https://ollama.com/install.sh | sh
nohup ollama serve > ollama.log 2>&1 &

ollama pull qwen2.5:3b
ollama pull qwen2.5:14b
ollama pull qwen3.5:9b # Select what you want

# Check
curl http://127.0.0.1:11434/api/version
```

Set `OLLAMA_URL` to use a server on another host (default `http://127.0.0.1:11434`).
