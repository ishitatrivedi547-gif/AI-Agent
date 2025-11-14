import os
import openai
from utils import get_env, safe_truncate
from dotenv import load_dotenv

load_dotenv()

MODEL = get_env('OPENROUTER_MODEL', 'meta-llama/llama-3.3-8b-instruct:free')
MAX_CONTEXT_CHARS = 3000


def build_system_prompt():
    return (
        "You are a helpful customer support assistant for Acme Inc. "
        "Answer clearly, politely, and provide step-by-step instructions when needed. "
        "If you don't know the answer, say you don't know and offer to escalate to a human."
    )


def assemble_prompt(history, retrieved_docs, user_message):
    """
    Build the conversation and context prompt for the model.
    """
    # Default history example if none is provided
    if not history:
        history = [{"role": "user", "content": "Hi!"}]

    # --- Build context from retrieved documents ---
    context_parts = []
    for d in retrieved_docs:
        context_parts.append(
            f"SOURCE: {d['id']}\n{safe_truncate(d['text'], 1200)}"
        )
    context_block = "\n---\n".join(context_parts)

    # --- Build prompt messages ---
    system = build_system_prompt()
    prompt_messages = [{"role": "system", "content": system}]

    # Include short summary of recent history (last 6 messages)
    for m in history[-6:]:
        prompt_messages.append(m)

    # Add retrieved document context if available
    if context_block:
        prompt_messages.append({
            "role": "system",
            "content": "Use the following documents to answer the user's question:\n" + context_block
        })

    # Add current user message
    prompt_messages.append({
        "role": "user",
        "content": user_message
    })

    return prompt_messages


def generate_answer(prompt_messages, temperature=0.0, max_tokens=400):
    """
    Send prompt to the model and return its response.
    """
    resp = openai.ChatCompletion.create(
        model=MODEL,
        messages=prompt_messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    answer = resp['choices'][0]['message']['content']
    return answer



