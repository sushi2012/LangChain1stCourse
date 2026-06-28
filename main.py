from dotenv import load_dotenv
from os import getenv
from groq import Groq

# 1. Correct class for Groq in LangChain is ChatGroq
from langchain_groq import ChatGroq
# 2. Use the standard tool decorator
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
# 3. Proper LangChain agent creation utility
from langchain.agents import create_agent
from tavily import TavilyClient
from langchain_tavily import TavilySearch
import os

# Execute the environment loader function
load_dotenv()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
client = Groq(api_key=getenv("GROQ_API_KEY"))

models = client.models.list()

for model in models.data:
    print(model.id)


def main():
    print("--- Hello from LangChain Course ---")
    
    # Initialize the ChatGroq model wrapper
    
    # Collect tools into a list
    tools = [TavilySearch()]
    
    # Initialize the agent graph
    llm = ChatGroq(model="openai/gpt-oss-20b")
    print(llm.model)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful assistant. "
            "When you need up-to-date information, call the `search` tool. "
            "Only use the tools provided to you; do not call brave_search or any other tool name."
        ),
    )

    result = agent.invoke({
    "messages": [
        HumanMessage(content="trending it jobs in market")
    ]
    })   
    
    print(result["messages"][-1].content)
if __name__=="__main__":
    main()