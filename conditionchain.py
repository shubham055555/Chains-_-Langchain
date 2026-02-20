from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
import os
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    model="mistralai/mistral-7b-instruct",
    temperature=0
)

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the feedback"
    )

pydantic_parser = PydanticOutputParser(pydantic_object=Feedback)
string_parser = StrOutputParser()

classification_prompt = PromptTemplate(
    template="""
Classify the sentiment of the following feedback text:

{feedback}

{format_instructions}
""",
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": pydantic_parser.get_format_instructions()
    },
)

classifier_chain = classification_prompt | model | pydantic_parser

positive_prompt = PromptTemplate(
    template="Write an appropriate response to the positive feedback:\n{feedback}",
    input_variables=["feedback"]
)

negative_prompt = PromptTemplate(
    template="Write an appropriate response to the negative feedback:\n{feedback}",
    input_variables=["feedback"]
)

branch_chain = RunnableBranch(
    (
        lambda x: x["classification"].sentiment == "positive",
        RunnableLambda(lambda x: {"feedback": x["feedback"]})
        | positive_prompt
        | model
        | string_parser
    ),
    (
        lambda x: x["classification"].sentiment == "negative",
        RunnableLambda(lambda x: {"feedback": x["feedback"]})
        | negative_prompt
        | model
        | string_parser
    ),
    RunnableLambda(lambda x: "Could not determine sentiment.")
)

chain = (
    {
        "classification": classifier_chain,
        "feedback": lambda x: x["feedback"]
    }
    | branch_chain
)

result = chain.invoke({"feedback": "this is wonderful  phone"})
print(result)