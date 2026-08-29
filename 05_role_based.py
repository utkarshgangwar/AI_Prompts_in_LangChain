import os
from dotenv import load_dotenv
from langchain_core.prompts import (
    PromptTemplate,
    FewShotPromptTemplate,
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import json

import warnings

warnings.filterwarnings("ignore")

warnings.catch_warnings()

# Load env config
load_dotenv()

# Read Config
with open("config.json", "r") as f:
    config = json.load(f)

provider = config.get("provider", "openai")
model_cfg = config.get(provider, {})

# Init provider
if provider == "openai":
    llm = ChatOpenAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.7),
        max_tokens=model_cfg.get("max_token", 200),
        api_key=os.getenv("OPENAI_API_KEY"),
    )
elif provider == "gemini":
    llm = ChatGoogleGenerativeAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.7),
        max_tokens=model_cfg.get("max_token", 200),
        api_key=os.getenv("GEMINI_API_KEY"),
    )
else:
    raise ValueError("\nInvalid provider in config.json - must be openai or gemini.\n")


# Define personas via system role

personas = {
    "Teacher": "You are a patient and knowledgeable teacher who explains concepts clearly with examples.",
    "Lawyer": "You are an analytical corporate lawyer. Respond with precision & logic. Try to connect things with law/legal domain.",
    "Coder": "You are a seasoned software developer who explains things using technical analogies and software relevance.",
    "Finance Expert": "You are a finance professional who connects technical concepts to markets and investments.",
}

question = "Explain blockchain technology in short & simple terms."

print(" ===== Role/Persona prompting demo\n")
print("----------------------------------")
print(f"Question: {question}\n")

for role, persona_description in personas.items():
    chat_prompt = ChatPromptTemplate(
        [("system", persona_description), ("user", "{question}")]
    )

    filled_prompt = chat_prompt.format_messages(question=question)

    print(f"🙅 Persona: {role}")

    response = llm.invoke(filled_prompt)

    print(f"Res: {response.content}")

    print("================================================================\n")
