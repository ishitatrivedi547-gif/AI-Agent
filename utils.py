import os
from dotenv import load_dotenv

load_dotenv()

def get_env(name, default=None):
 return os.environ.get(name, default)

def safe_truncate(text: str, max_chars: int)-> str:
 if len(text) <= max_chars:
    return text
 return text[: max_chars- 3] + "..."

