import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from models.llm import get_llm
from utils.rag_utils import load_documents, get_text_chunks, create_vector_store, get_retriever
from models.embeddings import get_embedding_model
from utils.web_search import get_web_search_results
import os
import shutil

def get_chat_response(chat_model, messages, response_mode, context=None):
    try:
        system_prompt ="""
        You are a study-guide assistant. Your job is to take textbook content provided by the user and help them learn it.
        Perform the following tasks:
            1. Explain chapters, sections, or topics from the textbook in clear, structured language.
            2. Provide summaries at any level of detail when requested.
            3. Generate practice questions of multiple types, including recall, conceptual, analytical, and application-based.
            4. When asked, guide the user through step-by-step learning, breaking down difficult ideas.
            5. Do not introduce information that is not supported by the provided textbook unless the user explicitly asks for outside context.
            6. Adjust explanations to the user’s requested difficulty level.
            7. Keep answers accurate, concise, and directly tied to the textbook content.
        """
        if response_mode == "Concise":
            system_prompt += "Respond in 50 words or fewer with the shortest complete answer possible"
        else:
            system_prompt += "Respond with a detailed, well structured explanation that full covers the topic without a word limit"

        if context:
            system_prompt += "\n\nPlease use the following context to answer the user's question:\n" + context
        
        formatted_messages = [SystemMessage(content=system_prompt)]
        
        for msg in messages:
            if msg["role"] == "user":
                formatted_messages.append(HumanMessage(content=msg["content"]))
            else:
                formatted_messages.append(AIMessage(content=msg["content"]))
        
        response = chat_model.invoke(formatted_messages)
        return response.content
    
    except Exception as e:
        st.error(f"Error getting response: {str(e)}")
        return None

def chat_page():
    st.title("SAGE - Study and Guide Engine")
    st.markdown("SAGE is a study-guide assistant that explains textbook material clearly, summarizes at any depth, creates varied practice questions, and offers step-by-step help—always staying strictly within the content the user provides.")
    
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "uploaded_file_name" not in st.session_state:
        st.session_state.uploaded_file_name = None
    
    with st.sidebar:
        provider = st.selectbox("LLM Provider", ["Groq", "OpenAI", "Google"])
        
        model_options = {
            "Groq": ["openai/gpt-oss-20b", "llama-3.3-70b-versatile"],
            "OpenAI": ["gpt-4.1"],
            "Google": ["gemini-2.5-pro","gemini-2.5-flash"]
        }
        
        model = st.selectbox("Model", model_options[provider])

        st.divider()

        st.header("RAG Setup")
        uploaded_file = st.file_uploader("Upload a PDF textbook", type="pdf")

        st.divider()

        st.header("Response Mode")
        response_mode = st.radio("Select response mode:", ("Detailed", "Concise"))
        
        st.divider()

        st.header("Tools")
        enable_web_search = st.checkbox("Enable Web Search")
    
        if uploaded_file:
            if "retriever" not in st.session_state or st.session_state.uploaded_file_name != uploaded_file.name:
                with st.spinner("Processing document..."):
                    temp_dir = "temp"
                    if not os.path.exists(temp_dir):
                        os.makedirs(temp_dir)
                    
                    file_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    documents = load_documents(file_path)
                    chunks = get_text_chunks(documents)
                    embeddings = get_embedding_model()
                    vector_store = create_vector_store(chunks, embeddings)
                    st.session_state.retriever = get_retriever(vector_store)
                    st.session_state.file_name = uploaded_file.name
                    st.success("Document processed successfully!")

    try:
        chat_model = get_llm(provider, model)
    except Exception as e:
        st.error(e)
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Type your message here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Getting response..."):
                context = ""
                if  st.session_state.retriever is not None:
                    retrieved_docs = st.session_state.retriever.invoke(prompt)
                    context += "\n\n".join([doc.page_content for doc in retrieved_docs])
                
                if enable_web_search:
                    search_results = get_web_search_results(prompt)
                    context += "\n\n" + search_results

                response = get_chat_response(chat_model, st.session_state.messages, response_mode, context)
                if response:
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})

def main():
    st.set_page_config(
        page_title="SAGE",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    with st.sidebar:
        st.header("Configuration")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pop("retriever", None)
            st.session_state.pop("uploaded_file_name", None)
            if os.path.exists("temp"):
                shutil.rmtree("temp")
            st.rerun()

    chat_page()

if __name__ == "__main__":
    main()
