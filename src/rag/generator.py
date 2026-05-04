from transformers import pipeline
from src.utils.config import LLM_MODEL
import re

pipe = pipeline(
    "text-generation",
    model=LLM_MODEL,
    max_new_tokens=150,
    clean_up_tokenization_spaces=False,
    device_map="auto",
)


def generate_answer(prompt):
    response = pipe(prompt)[0]["generated_text"]

    # Extract only answer
    if "Answer:" in response:
        response = response.split("Answer:")[-1]

    # Remove prompt remnants
    response = re.sub(r"You are a.*?\n", "", response, flags=re.DOTALL)

    return response.strip()
