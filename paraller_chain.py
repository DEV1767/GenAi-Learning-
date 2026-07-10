from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv() 

model1 = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

model2 = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text:\n\n{text}",
    input_variables=["text"],
)

prompt2 = PromptTemplate(
    template="Generate 5 short question-answer pairs from the following text:\n\n{text}",
    input_variables=["text"],
)

prompt3 = PromptTemplate(
    template="""
Merge the following into a well-formatted study document.

Notes:
{notes}

Quiz:
{quiz}
""",
    input_variables=["notes", "quiz"],
)

parser = StrOutputParser()

parallel_chain = RunnableParallel(
    notes=prompt1 | model1 | parser, quiz=prompt2 | model2 | parser
)

merge_chain = prompt3 | model2 | parser

chain = parallel_chain | merge_chain

text = """
Artificial Intelligence (AI) is the simulation of human intelligence by machines.
Machine Learning is a subset of AI.
Deep Learning is a subset of Machine Learning.
AI is widely used in healthcare, education, finance, and robotics.
"""

result = chain.invoke({"text": text})

print(result)

chain.get_graph().print_ascii()