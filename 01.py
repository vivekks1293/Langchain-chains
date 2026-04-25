#===================No Chain vs Simple Chain============================

import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import json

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

customer_feedback = """
I ordered a noise-cancelling headphone last week. 
Delivery was super fast, but the packaging was slightly damaged.
The sound quality is fantastic, and battery life easily lasts 2 days.
However, the Bluetooth sometimes disconnects when I move around.
"""

manual_prompt = f"""
Summarize the following customer feedback in 2-3 sentences.
Highlight positives and negatives clearly.

Feedback:
{customer_feedback}
"""


print("========================= Manual Chain ===========================")
manual_response = llm.invoke(manual_prompt)
print(manual_response.content.strip())

print("====================================================")

print("========================Chain-Based LLM  call ============================")
prompt_template = PromptTemplate(
    input_variables=["feedback"],
    template= (
        "Summarize the following customer feedback in 2-3 sentences.\n"
        "Highlight both the positives and negatives clearly.\n\n"
        "Feedback:\n{feedback}"
    )
)
print("====================================================")

chain = prompt_template | llm

response = chain.invoke({"feedback":customer_feedback})

print(response.content.strip())

