# Simple gen ai app using ollama
# Simple genai app with OpenAI
import os
from urllib import response
from dotenv import load_dotenv
from langchain_community.llms.ollama import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st


load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2")

prompt=ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant.Please respond to the question asked"),
    ("user","Question:{question}")
])  

st.title("Simple GenAI App with Ollama")
input_text=st.text_input("Enter your question here:")

#Ollama 
llm=Ollama(model="gemma:2b")
output_parser=StrOutputParser()
chain=prompt | llm | output_parser

if input_text:
    st.write(chain.invoke({"question":input_text}))
