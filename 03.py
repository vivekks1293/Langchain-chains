#====================================Sequential Chain non Linear==================================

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
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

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

product_description = """
Introducing the new EcoBrew Smart Coffee Maker — an energy-efficient device
that brews coffee via a smartphone app. It supports WiFi connectivity,
custom brew settings, and eco-friendly pods made from biodegradable materials.
Ideal for modern homes and sustainable coffee lovers.
"""

#extract product feature

feature_prompt = PromptTemplate(
    input_variables=["description"],
    template=(
        "Extract the 5 key product features from the following description:\n\n"
        "{description}\n\nReturn as a bullet list."
    ),
)
feature_chain = feature_prompt | llm | parser

#generate ad copy
ad_prompt = PromptTemplate(
    input_variables=["description"],
    template=(
        "Write a short, catchy advertisement for this product (max 3 sentences). "
        "Highlight its unique qualities:\n\n{description}"
    ),
)
ad_chain = ad_prompt | llm | parser

#SEO generate TAG

seo_prompt = PromptTemplate(
    input_variables=["description"],
    template=(
        "Generate 10 SEO-friendly keywords or hashtags for this product. "
        "Return as a comma-separated list.\n\n{description}"
    ),
)
seo_chain = seo_prompt | llm | parser

multiChain = RunnableParallel(
    {
        "features": feature_chain,
        "ad_copy": ad_chain,
        "seo_tags": seo_chain,
        "original_input": RunnablePassthrough()
    }
)

def combine_results(results: dict) -> str:
    """Combine all outputs into a structured final summary."""
    final_report = f"""
📦 PRODUCT INTELLIGENCE REPORT
-------------------------------
📝 Original Input:
{results['original_input']}

🌟 Key Features:
{results['features']}

💬 Ad Copy:
{results['ad_copy']}

🏷️ SEO Keywords:
{results['seo_tags']}
"""
    return final_report.strip()



print("=============================non linear output================================   \n")

result = multiChain.invoke({"description": product_description})

final_op = combine_results(result)
print(final_op)

print("=================================================================================")



