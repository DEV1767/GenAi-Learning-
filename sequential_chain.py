from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt1=PromptTemplate(
    template="Generate a detailed report on {topic} in 50 words",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="Generate a 2 pointer summary from the following text \n{text} ",
    input_variable=['text']
)

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

parser=StrOutputParser()

chain=prompt1| model |parser|prompt2 |model|parser

result=chain.invoke({'topic':"Unemployment in india"})

print(result)