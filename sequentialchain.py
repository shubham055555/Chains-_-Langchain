from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os 

load_dotenv()

prompt1 = PromptTemplate(
    template="generate a detailed report on  {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="generate a 5 pointer summary from the followin text {text}",
    input_variables=['text']
)

model = ChatOpenAI(

    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    model="mistralai/mistral-7b-instruct"

)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke ({"topic": " unemployement in india "})

print (result)

chain.get_graph().print_ascii()


