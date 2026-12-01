
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()


def main():

    print("Hello from langchain-course!")

    information = """Elon Musk is a technology entrepreneur and business leader.
He was born on June 28, 1971, in Pretoria, South Africa.
He is known for founding SpaceX and leading Tesla.
He is also associated with Neuralink, The Boring Company,
and xAI. SpaceX focuses on space exploration and reusable
rockets, while Tesla develops electric vehicles and clean
energy solutions. Musk is also involved in artificial
intelligence through xAI, which developed the Grok chatbot.
His work focuses on technology, innovation, space exploration,
electric mobility, and artificial intelligence."""

    summary_template = """
    Given the {information} about a person, create:

    1. A short summary.
    2. Two interesting facts about them.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    llm = ChatOllama(
        #model="gemma3:270m",
        model ="llama3.2",
        temperature=0
    )

    chain = summary_prompt_template | llm

    response = chain.invoke(
        {"information": information}
    )

    print(response.content)


if __name__ == "__main__":
    main()
