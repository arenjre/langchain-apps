from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

app = FastAPI()

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0
)

# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant"),
    ("human", "{input}")
])

# Chain
chain = prompt | llm


class PromptRequest(BaseModel):
    prompt: str


@app.get("/")
def home():
    return {
        "message": "Gemini LangChain App Running"
    }


@app.post("/ask")
def ask_ai(data: PromptRequest):
    try:
        result = chain.invoke({
            "input": data.prompt
        })

        return {
            "success": True,
            "response": result.content
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }