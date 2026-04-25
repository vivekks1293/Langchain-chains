#====================================Sequential Chain Linear==================================

import os, json
from dotenv import load_dotenv

# must be set BEFORE importing google.generativeai
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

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

customer_complaint = """
I ordered a smartphone last week, and it arrived late by three days.
The battery drains super fast, and the charging cable stopped working on day two.
Customer support didn’t respond to my email yet. This is really frustrating!
"""

summarize_prompt = PromptTemplate(
    input_variables=["complaint"],
    template="Summarize this customer complaint in 2 sentences:\n\n{complaint}",
)
summarize_chain = summarize_prompt | llm | parser

sentiment_prompt = PromptTemplate(
    input_variables=["summary"],
    template=(
        "Classify sentiment of this summary as Positive, Neutral, or Negative.\n"
        "Only output one word.\n\nSummary:\n{summary}"
    ),
)
sentiment_chain = sentiment_prompt | llm | parser


# rewriting professionally

rewrite_prompt = PromptTemplate(
    input_variables=["summary", "sentiment"],
    template=(
        "Rewrite the following complaint summary in a polite, empathetic, professional tone.\n"
        "Add sentiment tag at the end in brackets.\n\nSummary:\n{summary}\nSentiment: {sentiment}"
    )
)

rewrite_chain = rewrite_prompt | llm | parser

def process_complaint(complaint: str) -> str:
    summary = summarize_chain.invoke({"complaint": complaint})
    sentiment = sentiment_chain.invoke({"summary": summary})
    rewritten = rewrite_chain.invoke({"summary": summary, "sentiment": sentiment})
    return rewritten


print("=====================Sequential Chian===========================")

result = process_complaint(customer_complaint)
print(result)


print("\n\n==================================================================")