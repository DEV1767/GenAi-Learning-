from dotenv import load_dotenv
from typing import Literal

from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser,
)
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)

load_dotenv()

# ----------------- Model -----------------

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

# ----------------- Pydantic Model -----------------

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the feedback"
    )

# ----------------- Parsers -----------------

parser = PydanticOutputParser(pydantic_object=Feedback)
str_parser = StrOutputParser()

# ----------------- Sentiment Classifier Prompt -----------------

classifier_prompt = PromptTemplate(
    template="""
Classify the sentiment of the following feedback.

Feedback:
{feedback}

{format_instructions}
""",
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

classifier_chain = classifier_prompt | model | parser

# ----------------- Response Prompts -----------------

positive_prompt = PromptTemplate(
    template="""
Write an appropriate response to this positive feedback.

Feedback:
{feedback}
""",
    input_variables=["feedback"],
)

negative_prompt = PromptTemplate(
    template="""
Write an appropriate response to this negative feedback.

Feedback:
{feedback}
""",
    input_variables=["feedback"],
)

# ----------------- Keep Original Feedback -----------------

chain = (
    RunnablePassthrough.assign(
        sentiment=classifier_chain
    )
    | RunnableBranch(
        (
            lambda x: x["sentiment"].sentiment == "positive",
            positive_prompt | model | str_parser,
        ),
        (
            lambda x: x["sentiment"].sentiment == "negative",
            negative_prompt | model | str_parser,
        ),
        RunnableLambda(
            lambda x: "Could not determine the sentiment."
        ),
    )
)

# ----------------- Test -----------------

result = chain.invoke(
    {
        "feedback": "This is a terrible phone."
    }
)

print(result)