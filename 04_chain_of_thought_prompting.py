import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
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


# Direct
direct_template = PromptTemplate(input_variables=["question"], template="{question}")

cot_template = PromptTemplate(
    input_variables=["questions"],
    template="Let's think step by step before answering.\n\n{question}\nNow give the final concise answer",
)

questions = [
    "If a bat and a ball cost $1.50 in total and the bat costs $1.00 more than the ball, how much does the ball cost?",
    "If 5 machines take 5 minutes to make 5 widgets, how long will 100 machines take to make 100 widgets?",
]


def run_and_print(formatted_prompt: str):
    try:
        response = llm.invoke(formatted_prompt)
        if hasattr(response, "content"):
            return response.content
        else:
            return str(response)
    except Exception as e:
        return f"[Invocation Error]: {e}"


for i, q in enumerate(questions, start=1):
    print(f"===== Question {i} =====")
    print(f"Q: {q}\n")

    # Direct/zero-shot prompting
    direct_prompt = direct_template.format(question=q)
    print(">> Direct prompt sent: <<")
    print(direct_prompt)
    print("\nModal Response(Direct Prompt):\n")
    direct_res = run_and_print(direct_prompt)
    print(direct_res)

    # COT prompting
    cot_prompt = cot_template.format(question=q)
    print(">> COT prompt sent: <<")
    print(cot_prompt)
    print("\nModal Response(COT Prompt):\n")
    cot_res = run_and_print(cot_prompt)
    print(cot_res)

    print("-" * 10)
