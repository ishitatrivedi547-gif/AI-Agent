import os
from flask import Flask, request, jsonify, render_template, send_from_directory
import google.generativeai as genai
import requests
import json

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Get API key and model from .env
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-8b-instruct:free")  # default model

# Base URL for OpenRouter
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Initialize chat history
history = []  # list of {role, content} dictionaries


def build_context(user_message: str):
    """
    Build the context to send to the OpenRouter API.
    It combines previous messages and the new user input.
    """
    context_parts = []

    # Include previous history if any
    for msg in history:
        context_parts.append({"role": msg["role"], "content": msg["content"]})

    # Add current user message
    context_parts.append({"role": "user", "content": user_message})

    return context_parts


def ask_agent(user_message: str):
    """
    Send the user message and chat history to OpenRouter API.
    """
    global history

    # Build conversation context
    messages = build_context(user_message)


    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    #
    # data = {
    #     "model": OPENROUTER_MODEL,
    #     "messages": messages
    # }
    data = {
        "model": OPENROUTER_MODEL,  # Optional
        "messages": [
            {
                "role": "user",
                "content": messages[-1]["content"]
            }
        ]
    }

    try:
        response = requests.post(BASE_URL, headers=headers, data=json.dumps(data))
        response.raise_for_status()
        result = response.json()

        # Extract assistant reply
        reply = result["choices"][0]["message"]["content"]

        # Update history
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})

        print(f"Agent: {reply}\n")

    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")


if __name__ == "__main__":
    print("🤖 Customer Support Agent (OpenRouter)")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break
        ask_agent(user_input)


