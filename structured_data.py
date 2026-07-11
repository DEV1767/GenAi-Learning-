from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Load environment variables
load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# Define the output schema
class Facts(BaseModel):
    fact_1: str = Field(description="First fact about the topic")
    fact_2: str = Field(description="Second fact about the topic")
    fact_3: str = Field(description="Third fact about the topic")
    fact_4: str = Field(description="Fourth fact about the topic")
    fact_5: str = Field(description="Fifth fact about the topic")

# Create parser
parser = JsonOutputParser(pydantic_object=Facts)

# Prompt
prompt = PromptTemplate(
    template="""
Give me 5 interesting facts about {topic}.

{format_instructions}
""",
    input_variables=["topic"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

# Create chain
chain = prompt | model | parser

# Invoke chain
result = chain.invoke({
    "topic": "Black Hole"
})

print(result)