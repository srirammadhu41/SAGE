from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from config.config import GROQ_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY

def get_groq_model(model="llama3-8b-8192", temperature=0):
    try:
        return ChatGroq(
            api_key=GROQ_API_KEY,
            model=model,
            temperature=temperature
        )
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq model: {e}")

def get_openai_model(model="gpt-3.5-turbo", temperature=0):
    try:
        return ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model=model,
            temperature=temperature
        )
    except Exception as e:
        raise RuntimeError(f"Failed to initialize OpenAI model: {e}")

def get_google_model(model="gemini-1.5-pro-latest", temperature=0):
    try:
        return ChatGoogleGenerativeAI(
            google_api_key=GOOGLE_API_KEY,
            model=model,
            temperature=temperature,
            convert_system_message_to_human=True
        )
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Google model: {e}")

def get_llm(provider="Groq", model="llama3-8b-8192", temperature=0):
    if provider == "Groq":
        return get_groq_model(model, temperature)
    elif provider == "OpenAI":
        return get_openai_model(model, temperature)
    elif provider == "Google":
        return get_google_model(model, temperature)
    else:
        raise ValueError("Invalid LLM provider specified.")