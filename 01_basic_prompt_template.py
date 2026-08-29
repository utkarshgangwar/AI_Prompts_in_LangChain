import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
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


# create and use a prompttemplate

promt_template = PromptTemplate(
    input_variables=["topic", "style"],
    template="Write a short poem about {topic} in {style}",
)

# Dynamically fill in variable in the prompt
filled_prompt = promt_template.format(topic="Machine Learning", style="gen-z accent")

print("--- Prompt template demo ---\n")
print(f"Filled Prompt: \n {filled_prompt}\n")
print("--- Prompt template demo ---\n")

response = llm.invoke(filled_prompt)

print("-- Response ---\n")
print(response.content)
