#A FastAPI web server that exposes a LangChain translation pipeline as an HTTP API using LangServe.
#Send text + target language → it calls Groq LLM → returns translated text.

from fastapi import FastAPI

from langchain_community.llms.ollama import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langserve import add_routes

import os
from dotenv import load_dotenv
from prompt_toolkit import prompt
load_dotenv()
groq_api_key = os.getenv("GROK_API_KEY")

# Define the model, prompt template, and output parser
model=ChatGroq(api_key=groq_api_key, model="openai/gpt-oss-120b")
system_template="Translate the following into {language}:"
prompt_template=ChatPromptTemplate.from_messages(
    [("system",system_template),("user","{text}")]
    )
parser=StrOutputParser()

# Create the chain
chain=prompt_template | model | parser

app = FastAPI(title="Langchain Server",
              version="0.1",
              description="A simple Langchain server using FastAPI")

#App defination
add_routes(app, chain, path="/chain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8000)