# --- Language Model Configurations ---

# Models used for generating questions. Add or remove model names as needed.
# Ensure these models are available through your configured LLM provider (e.g., Groq).
GENERATOR_MODELS = [
    "deepseek-r1-distill-llama-70b",
    "gemma2-9b-it",
    "openai/gpt-oss-120b"
]

# Model used for evaluating the generated questions.
# Using a single, powerful model for evaluation ensures consistency.
EVALUATOR_MODEL = "deepseek-r1-distill-llama-70b"

# --- Embedding and Retrieval Configurations ---

# The embedding model to use for creating vector representations of the document.
# This model should be available in your local Ollama instance.
EMBEDDING_MODEL = "nomic-embed-text:latest"

# --- Document Processing Configurations ---

# The size of text chunks (in characters) when splitting the document.
# Adjusting this can affect the context provided to the LLM.
CHUNK_SIZE = 1000

# The number of characters of overlap between adjacent chunks.
# This helps maintain context continuity across chunks.
CHUNK_OVERLAP = 500
