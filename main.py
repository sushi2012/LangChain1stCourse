from dotenv import load_dotenv
from pathlib import Path

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv(Path(__file__).resolve().parent / ".env")

information = """
Elon Musk is the CEO of Tesla and SpaceX.
He was born in South Africa.
"""

summary_template = """
Given the information {information} about a person, provide:

1. A short summary
2. Two interesting facts.
"""

prompt = PromptTemplate(
    input_variables=["information"],
    template=summary_template,
)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

chain = prompt | llm

response = chain.invoke(
    {"information": information}
)

print(response.content)