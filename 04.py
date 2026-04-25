#====================================Router Chain================================================

import os
import json
from dotenv import load_dotenv

# must be set BEFORE importing google.generativeai
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

load_dotenv()


with open("config.json", "r") as f:
    config = json.load(f)

provider = config["provider"]

if provider == "openai":
    llm = ChatOpenAI(
        model = config["openai"]["model"],
        temperature = config["openai"]["temperature"],
        max_tokens = config["openai"]["max_tokens"],
        api_key = os.getenv("OPEN_API_KEY"),
    )
elif provider == "gemini":
    llm = ChatGoogleGenerativeAI(
            model = config["gemini"]["model"],
            temperature = config["gemini"]["temperature"],
            max_tokens = config["gemini"]["max_tokens"],
            google_api_key = os.getenv("GEMINI_API_KEY")
        )
else:
    raise ValueError("Invalid provider in config.json -  must be 'openai' or 'gemini'.")

parser = StrOutputParser()

messages = [
    "My order arrived late and one item was missing.",
    "Can you share your enterprise pricing plans?",
    "I’m getting an authentication error while using your API.",
]

supportPrompt = PromptTemplate(
    input_variables=["message"], 
    template=(
        "You are a customer support assistant.\n"
        "Respond professionally to this issue and suggest a resolution.\n\nMessage:\n{message}"
    ),
)

supportChain = supportPrompt | llm | parser

sales_prompt = PromptTemplate(
    input_variables=["message"],
    template=(
        "You are a sales representative.\n"
        "Respond warmly, providing pricing and feature details.\n\nMessage:\n{message}"
    ),
)
sales_chain = sales_prompt | llm | parser

tech_prompt = PromptTemplate(
    input_variables=["message"],
    template=(
        "You are a technical support engineer.\n"
        "Provide a concise troubleshooting step or explanation.\n\nMessage:\n{message}"
    ),
)
tech_chain = tech_prompt | llm | parser

#router prompt

router_prompt = PromptTemplate(
    input_variables=["message"],
    template=(
        "Classify this message into one of these categories:\n"
        "1. Support\n2. Sales\n3. Technical\n\n"
        "Message:\n{message}\n\n"
        "Only return the category name."
    ),
)
router_chain = router_prompt | llm | parser

router = RunnableBranch(
    (
        lambda x : "support" in x.lower(),
        supportChain
    ),
    (
        lambda x: "sales" in x.lower() or "pricing" in x.lower(),
        sales_chain
    ),
    (
        lambda x: "technical" in x.lower() or "api" in x.lower() or "error" in x.lower(),
        tech_chain,
    ),
    RunnablePassthrough()
)

def process_message(msg: str):
    """Route message to the correct chain."""
    print("💬 Incoming Message:")
    print(msg)
    print("-----------------------------")

    category = router_chain.invoke({"message": msg})
    response = router.invoke(category)

    print(f"📦 Routed Category: {category}")
    print(f"🧠 Assistant Response:\n{response}\n")
    print("==============================================\n")

print("🔗 ROUTER CHAIN DEMONSTRATION — Intelligent Message Routing\n")

for msg in messages:
    process_message(msg)