import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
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


# Define Few Shot examples
examples = [
    {"movie": "The Shawshank Redemption", "genre": "Genre Found -> Drama"},
    {"movie": "The Matrix", "genre": "Genre Found -> Sci-fi"},
    {"movie": "The Avengers", "genre": "Genre Found -> Sci-fi, Action"},
]

# Template for one example
example_prompt = PromptTemplate(
    input_variables=["movie", "genre"], template="Movie: {movie}\nGenre: {genre}\n"
)

# Create few shot prompt template
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Movie: {movie}\nGenre:",
    input_variables=["movie"],
)

query = {"movie": "Inception"}

print("----- Simple Prompting Demonstration -----")
print("--------------------------------------------")
no_fewshot_prompt = f"What genre does this movie '{query['movie']} belong to?"
response_plain = llm.invoke(no_fewshot_prompt)
print("Model response: ")
print(response_plain.content)
print("--------------------------------------------\n")

print("----- Few-Shot Prompting Demonstration -----\n")
print("--------------------------------------------\n")
formatted_prompt = few_shot_prompt.format(**query)
response_few_shot = llm.invoke(formatted_prompt)
print("Model response: ")
print(response_few_shot.content)
print("--------------------------------------------\n")
