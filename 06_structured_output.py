import os
from dotenv import load_dotenv
import json

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

import warnings

warnings.filterwarnings("ignore")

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


# Step 1 >> Define output schema (Pydantic)
class ReviewAnalysis(BaseModel):
    title: str = Field(
        description = "A short description title summarizing the review content."
    )
    summary: str = Field(
        description = "A concise 2-3 sentences summary of the customer's opinion"
    )
    sentiment: str = Field(
        description = "Overall sentiment of the review(Positive, Negative or Neutral)"
    )