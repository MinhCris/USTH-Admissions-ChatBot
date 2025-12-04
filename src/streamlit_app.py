# === IMPORT CÁC THƯ VIỆN CẦN THIẾT ===
import streamlit as st
from dotenv import load_dotenv
import PyPDF2
import numpy as np
# Import the search function
from search_embeddings import search_vector_store, seed_vector_store
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import uuid
import nest_asyncio
from chat_interface import generate_answer, generate_answer_stream
import asyncio 
from newspaper import Article
import requests
from bs4 import BeautifulSoup
import re

# Apply nest_asyncio to allow nested event loops
nest_asyncio.apply()

# === THIẾT LẬP GIAO DIỆN TRANG WEB ===


def setup_page():
    st.set_page_config(
        page_title="USTH AI Assistant",
        page_icon="💬",
        layout="wide"
    )

# === KHỞI TẠO ỨNG DỤNG ===


def initialize_app():
    load_dotenv()
    setup_page()

# === THANH CÔNG CỤ BÊN TRÁI ===


def extract_text_from_url(url):
    try:
        # Initialize Article object
        article = Article(url)
        article.download()
        article.parse()
        
        # Get the main content
        text = article.text
        
        # If no text was extracted, try using BeautifulSoup
        if not text:
            response = requests.get(url)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Break into lines and remove leading and trailing space on each
            lines = (line.strip() for line in text.splitlines())
            # Break multi-headlines into a line each
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            # Drop blank lines
            text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return text, article.title if article.title else url
    except Exception as e:
        st.error(f"Error extracting text from URL: {str(e)}")
        return None, None

def setup_sidebar():
    with st.sidebar:
        st.title("⚙️ Cấu hình")

        st.header("📚 Nguồn dữ liệu")
        data_source = st.radio("Chọn nguồn dữ liệu:", [
                               "URLs", "Tải lên PDF"])
        
        # Initialize session state for current source if not exists
        if "current_source" not in st.session_state:
            st.session_state.current_source = None
        
        if data_source == "URLs":
            url = st.text_input("Nhập URL website:", placeholder="https://example.com")
            if url and st.button("Crawl dữ liệu"):
                if st.session_state.current_source != url:
                    with st.spinner("🔍 Đang lấy dữ liệu từ website..."):
                        try:
                            # Extract text from URL
                            text, title = extract_text_from_url(url)
                            if text:
                                # Split text into chunks
                                text_splitter = RecursiveCharacterTextSplitter(
                                    chunk_size=1000,
                                    chunk_overlap=200,
                                    length_function=len,
                                    separators=["\n\n", "\n", " ", ""]
                                )
                                chunks = text_splitter.split_text(text)
                                
                                # Create documents for vector database
                                documents = []
                                for i, chunk in enumerate(chunks):
                                    doc = Document(
                                        page_content=chunk,
                                        metadata={
                                            "source": url,
                                            "title": title,
                                            "description": f"Website content from: {url}",
                                            "chunk_number": i + 1
                                        }
                                    )
                                    documents.append(doc)
                                
                                # Insert into vector store
                                vectorstore = seed_vector_store(
                                    documents=documents,
                                    db_type="chroma",  # Default to Chroma
                                    collection_name="school_data"
                                )
                                
                                st.session_state.current_source = url
                                st.success(f"Đã crawl và xử lý website thành công! ({len(chunks)} chunks)")
                        except Exception as e:
                            st.error(f"Lỗi khi xử lý website: {str(e)}")
                            st.session_state.current_source = None
            return data_source, None
            
        elif data_source == "Tải lên PDF":
            uploaded_file = st.file_uploader("Chọn file PDF", type="pdf")
            if uploaded_file is not None:
                # Check if this is a new file
                if st.session_state.current_source != uploaded_file.name:
                    with st.spinner("Đang xử lý file PDF..."):
                        try:
                            pdf_reader = PyPDF2.PdfReader(uploaded_file)
                            text = ""
                            for page in pdf_reader.pages:
                                text += page.extract_text()
                            
                            # Split text into chunks
                            text_splitter = RecursiveCharacterTextSplitter(
                                chunk_size=1000,
                                chunk_overlap=200,
                                length_function=len,
                                separators=["\n\n", "\n", " ", ""]
                            )
                            chunks = text_splitter.split_text(text)
                            
                            # Create documents for vector database
                            documents = []
                            for i, chunk in enumerate(chunks):
                                doc = Document(
                                    page_content=chunk,
                                    metadata={
                                        "source": uploaded_file.name,
                                        "title": uploaded_file.name,
                                        "description": f"PDF document: {uploaded_file.name}",
                                        "chunk_number": i + 1
                                    }
                                )
                                documents.append(doc)
                            
                            # Insert into vector store
                            vectorstore = seed_vector_store(
                                documents=documents,
                                db_type="chroma",  # Default to Chroma
                                collection_name="school_data"
                            )
                            
                            st.session_state.current_source = uploaded_file.name
                            st.success(f"Đã tải và xử lý file PDF thành công! ({len(chunks)} chunks)")
                        except Exception as e:
                            st.error(f"Lỗi khi xử lý file PDF: {str(e)}")
                            st.session_state.current_source = None
            return data_source, None
        return data_source, None

# === GIAO DIỆN CHAT CHÍNH ===


def setup_chat_interface():
    st.title("💬 USTH AI Assistant")
    st.caption("🚀 Trợ lý AI cho sinh viên USTH")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Tôi có thể giúp gì cho bạn?"}]

    for msg in st.session_state.messages:
        role = "assistant" if msg["role"] == "assistant" else "human"
        st.chat_message(role).write(msg["content"])

# === XỬ LÝ TIN NHẮN NGƯỜI DÙNG ===


async def handle_user_input():
    prompt = st.chat_input("Hãy hỏi tôi bất cứ điều gì!")
    if prompt:
        st.session_state.messages.append(
            {"role": "human", "content": prompt})
        st.chat_message("human").write(prompt)

        # Create a placeholder for the assistant's response
        with st.spinner("🔍 Đang tìm kiếm thông tin liên quan..."):
            # Search using the text directly
            results = search_vector_store(prompt)
            print("PROMPT: ", prompt)
            print("RESULTS: ", results)

            # Format results
            formatted_results = []
            for doc in results:
                formatted_results.append({
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "chunk_number": doc.metadata.get("chunk_number", "Unknown")
                })

        # Generate AI response with a different spinner
        with st.spinner("🤖 Đang tạo câu trả lời..."):
            ai_response = await generate_answer(prompt, results)
            print("AI response: ", ai_response)
            st.session_state.messages.append(
                    {"role": "assistant", "content": ai_response})
            st.chat_message("assistant").write(ai_response)

    

# === HÀM CHÍNH ===


def main():
    initialize_app()
    data_source, pdf_text = setup_sidebar()
    setup_chat_interface()
    
    # Create event loop and run async function
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(handle_user_input())
    loop.close()


# Chạy ứng dụng
if __name__ == "__main__":
    main()

# streamlit run streamlit_app.py