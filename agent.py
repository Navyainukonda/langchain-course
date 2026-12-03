
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch



# """ @tool
# def search(query: str) -> str:
#     """Search for information on the internet.

#     Args:
#         query: The search query.

#     Returns:
#         Search results.
#     """
#     print(f"Searching for {query}")
#     #return "Tokyo weather is Sunny"
#     return tavily.search(query=query)

# """

llm = ChatOllama(model="llama3.2")

tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)


def run_agent():
    print("Hello!")

    result = agent.invoke({
        "messages": [
            HumanMessage(content="What is the weather in Tokyo?")
        ]
    })

    print(result["messages"][-1].content)


if __name__ == "__main__":
    run_agent()

"""  Tool-Calling AI Agent using LangChain and Ollama

This code demonstrates how to build a simple tool-calling AI agent using LangChain and Ollama. The main purpose of this application is to allow an LLM to understand user queries, decide which tool needs to be executed, call that tool, and generate a final response based on the tool's output.

In this implementation, I used **LangChain** as the framework to build the AI agent and connect the LLM with external tools. I used **Ollama** to run the Llama 3.2 model locally without depending on a paid API. The `ChatOllama` class is used to integrate the Ollama model with LangChain.

I used **dotenv** to load environment variables from a `.env` file. This is useful for managing API keys and configuration securely without hardcoding them into the application.

I used the **@tool decorator** to convert a normal Python function into a LangChain tool. In this code, I created a function called `search()` that accepts a query as input and returns search results. The function has a name, input parameter, return type, and docstring. The docstring is important because it helps the agent understand what the tool does and when it should be used.

Next, I created a list called `tools` to store the available tools and used the `create_agent()` function to create the AI agent. While creating the agent, I passed two important parameters: the LLM model and the list of tools. This allows the agent to use the Llama 3.2 model for reasoning and the search function to perform the required task.

I used **HumanMessage** to represent the user's input in a structured message format. The `agent.invoke()` method is used to execute the agent by passing the user's query. For example, when the user asks, "What is the weather in Tokyo?", the agent understands the query, decides whether the search tool is required, invokes the search function if selected, receives the tool output, and generates a final response.

Finally, I used `result["messages"][-1].content` to access and print the final AI response from the agent.

**Overall, this implementation demonstrates how an LLM can go beyond generating text and use external Python functions through tool calling.** It is a basic example of an AI agent that can understand user intent, select tools, execute tasks, and generate responses based on the results. """