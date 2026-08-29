import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import json

# Load env config
load_dotenv()

# Read Config
with open("config.json", "r") as f:
    config = json.load(f)

provider = config["provider"]

# Init provider
if provider == "openai":
    llm = ChatOpenAI(
        model=config["openai"]["model"],
        temperature=config["openai"]["temperature"],
        max_tokens=config["openai"]["max_token"],
        api_key=os.getenv("OPENAI_API_KEY"),
    )
elif provider == "gemini":
    llm = ChatGoogleGenerativeAI(
        model=config["gemini"]["model"],
        temperature=config["gemini"]["temperature"],
        max_tokens=config["gemini"]["max_token"],
        api_key=os.getenv("GEMINI_API_KEY"),
    )
else:
    raise ValueError("\nInvalid provider in config.json - must be openai or gemini.\n")


# chat prompt template
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a creative assistant who writes in a friendly tone"),
    ("user", "Write a short greeting message for someone who just started learning {subject}")
])

print("--- chat prompt template demo ---\n")
print(f"Chat Prompt: \n {chat_prompt}\n")
print("--- chat prompt template demo ---\n")

filled_prompt = chat_prompt.format_messages(subject="Object oriented programming")

print("--- Filled prompt template demo ---\n")
print(f"Filled Prompt: \n {filled_prompt}\n")
print("---Filled prompt template demo ---\n")