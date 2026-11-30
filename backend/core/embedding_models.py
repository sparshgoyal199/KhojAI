from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

MAX_TOKENS = 250

tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-4B"),
    max_tokens=MAX_TOKENS,
)
