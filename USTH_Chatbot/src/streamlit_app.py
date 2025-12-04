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
from gtts import gTTS
import tempfile
import os
import io
import base64

# Apply nest_asyncio to allow nested event loops
nest_asyncio.apply()

# === LANGUAGE SETTINGS ===
UI_TEXTS = {
    "vi": {
        "title": "💬 USTH AI Assistant",
        "caption": "🚀 Trợ lý AI cho sinh viên USTH",
        "suggested_questions_title": "💡 Câu hỏi gợi ý",
        "suggested_questions": [
            ("📚 Các chương trình đào tạo của USTH?", "Các chương trình đào tạo của USTH?"),
            ("🎓 Quy trình tuyển sinh như thế nào?", "Quy trình tuyển sinh như thế nào?"),
            ("💰 Học phí và học bổng?", "Học phí và học bổng?"),
            ("🏫 Cơ sở vật chất của trường?", "Cơ sở vật chất của trường?")
        ],
        "welcome_message": "Tôi có thể giúp gì cho bạn?",
        "chat_input_placeholder": "Nhập câu hỏi của bạn...",
        "audio_button_help": "Nghe câu trả lời",
        "searching_spinner": "🔍 Đang tìm kiếm thông tin liên quan...",
        "generating_spinner": "🤖 Đang tạo câu trả lời...",
        "generating_online_spinner": "🤖 Đang tạo câu trả lời với thông tin từ internet...",
        "sidebar_title": "⚙️ Cấu hình",
        "online_search_label": "🌐 Tìm kiếm trực tuyến",
        "online_search_help": "Kích hoạt tìm kiếm thông tin từ internet để có câu trả lời cập nhật hơn",
        "online_search_enabled": "✅ Tìm kiếm trực tuyến đã được kích hoạt!",
        "online_search_disabled": "💡 Bật tìm kiếm trực tuyến để có thông tin cập nhật nhất",
        "data_source_title": "📚 Nguồn dữ liệu",
        "data_source_label": "Chọn nguồn dữ liệu:",
        "data_source_options": ["URLs", "Tải lên PDF"],
        "url_input_placeholder": "https://example.com",
        "url_input_label": "Nhập URL website:",
        "crawl_button": "Crawl dữ liệu",
        "crawling_spinner": "🔍 Đang lấy dữ liệu từ website...",
        "crawl_success": "Đã crawl và xử lý website thành công!",
        "pdf_upload_label": "Chọn file PDF",
        "processing_pdf_spinner": "Đang xử lý file PDF...",
        "pdf_success": "Đã tải và xử lý file PDF thành công!"
    },
    "en": {
        "title": "💬 USTH AI Assistant",
        "caption": "🚀 AI Assistant for USTH Students",
        "suggested_questions_title": "💡 Suggested Questions",
        "suggested_questions": [
            ("📚 USTH training programs?", "What are USTH's training programs?"),
            ("🎓 Admission process?", "What is the admission process?"),
            ("💰 Tuition and scholarships?", "What about tuition fees and scholarships?"),
            ("🏫 Campus facilities?", "What are the campus facilities?")
        ],
        "welcome_message": "How can I help you?",
        "chat_input_placeholder": "Enter your question...",
        "audio_button_help": "Listen to response",
        "searching_spinner": "🔍 Searching for relevant information...",
        "generating_spinner": "🤖 Generating response...",
        "generating_online_spinner": "🤖 Generating response with internet information...",
        "sidebar_title": "⚙️ Configuration",
        "online_search_label": "🌐 Online Search",
        "online_search_help": "Enable internet search for more up-to-date answers",
        "online_search_enabled": "✅ Online search enabled!",
        "online_search_disabled": "💡 Enable online search for the latest information",
        "data_source_title": "📚 Data Source",
        "data_source_label": "Choose data source:",
        "data_source_options": ["URLs", "Upload PDF"],
        "url_input_placeholder": "https://example.com",
        "url_input_label": "Enter website URL:",
        "crawl_button": "Crawl Data",
        "crawling_spinner": "🔍 Fetching data from website...",
        "crawl_success": "Successfully crawled and processed website!",
        "pdf_upload_label": "Choose PDF file",
        "processing_pdf_spinner": "Processing PDF file...",
        "pdf_success": "Successfully uploaded and processed PDF file!"
    }
}

# === VOICE INPUT/OUTPUT FUNCTIONS ===

def text_to_speech(text, language="vi"):
    """Convert text to speech using gTTS"""
    try:
        tts = gTTS(text=text, lang=language, slow=False)
        # Create a temporary file to store the audio
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            tts.save(fp.name)
            return fp.name
    except Exception as e:
        st.error(f"Error converting text to speech: {str(e)}")
        return None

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
    
    # Initialize language state early - default to English
    if "language" not in st.session_state:
        st.session_state.language = "en"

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

def process_documents(text, source_name, source_type="website"):
    """Process text into documents and add to vector store"""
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
                "source": source_name,
                "title": source_name,
                "description": f"{source_type} content: {source_name}",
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
    
    return len(chunks)

def setup_sidebar():
    # Get current language texts
    texts = UI_TEXTS[st.session_state.language]
    
    with st.sidebar:
        # Title and language dropdown in same row
        col1, col2 = st.columns([2, 1])
        with col1:
            st.title(texts["sidebar_title"])
        with col2:
            # Language dropdown next to title
            current_lang = st.session_state.language
            
            # Clean dropdown with flag and language code
            language_option = st.selectbox(
                "",
                options=["EN", "VN"],
                index=0 if current_lang == "en" else 1,
                label_visibility="visible",
                key="language_dropdown"
            )
            
            # Handle language change
            new_lang = "en" if language_option == "EN" else "vi"
            if new_lang != current_lang:
                print(f"Language dropdown changed: changing from {current_lang} to {new_lang}")
                st.session_state.language = new_lang
                st.rerun()

        # Online Search toggle
        online_search_enabled = st.toggle(
            texts["online_search_label"], 
            value=False,
            help=texts["online_search_help"]
        )
        
        # Store the online search state in session
        st.session_state.online_search_enabled = online_search_enabled
        
        if online_search_enabled:
            st.success(texts["online_search_enabled"])
        else:
            st.info(texts["online_search_disabled"])

        st.header(texts["data_source_title"])
        data_source = st.radio(texts["data_source_label"], texts["data_source_options"])
        
        # Initialize session state for current source if not exists
        if "current_source" not in st.session_state:
            st.session_state.current_source = None
        
        if data_source == texts["data_source_options"][0]:  # URLs
            url = st.text_input(texts["url_input_label"], placeholder=texts["url_input_placeholder"])
            if url and st.button(texts["crawl_button"]):
                if st.session_state.current_source != url:
                    with st.spinner(texts["crawling_spinner"]):
                        try:
                            # Extract text from URL
                            text, title = extract_text_from_url(url)
                            if text:
                                chunk_count = process_documents(text, url, "website")
                                st.session_state.current_source = url
                                st.success(f"{texts['crawl_success']} ({chunk_count} chunks)")
                        except Exception as e:
                            st.error(f"Lỗi khi xử lý website: {str(e)}")
                            st.session_state.current_source = None
            return data_source, None
            
        elif data_source == texts["data_source_options"][1]:  # PDF
            uploaded_file = st.file_uploader(texts["pdf_upload_label"], type="pdf")
            if uploaded_file is not None:
                # Check if this is a new file
                if st.session_state.current_source != uploaded_file.name:
                    with st.spinner(texts["processing_pdf_spinner"]):
                        try:
                            pdf_reader = PyPDF2.PdfReader(uploaded_file)
                            text = ""
                            for page in pdf_reader.pages:
                                text += page.extract_text()
                            
                            chunk_count = process_documents(text, uploaded_file.name, "PDF")
                            st.session_state.current_source = uploaded_file.name
                            st.success(f"{texts['pdf_success']} ({chunk_count} chunks)")
                        except Exception as e:
                            st.error(f"Lỗi khi xử lý file PDF: {str(e)}")
                            st.session_state.current_source = None
            return data_source, None
        return data_source, None

# === GIAO DIỆN CHAT CHÍNH ===

async def handle_suggested_question(question):
    """Handle suggested question clicks and generate AI response"""
    # Add user message immediately
    st.session_state.messages.append({"role": "human", "content": question})
    
    # Get online search setting and language
    use_online_search = getattr(st.session_state, 'online_search_enabled', False)
    language = st.session_state.language
    texts = UI_TEXTS[language]
    
    print(f"handle_suggested_question - Language: {language}, Question: {question}")
    
    # Initialize results variable
    results = None
    
    # Only search local vector store if online search is disabled
    if not use_online_search:
        with st.spinner(texts["searching_spinner"]):
            results = search_vector_store(question)
            print("PROMPT: ", question)
            print("RESULTS: ", results)
    else:
        # Skip local search when online search is enabled
        print("PROMPT: ", question)
        print("Online search enabled - skipping local vector store search")

    # Generate AI response
    if use_online_search:
        with st.spinner(texts["generating_online_spinner"]):
            # Create event loop and run async function
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            ai_response = loop.run_until_complete(generate_answer(question, results, use_online_search=use_online_search, language=language))
            loop.close()
            
            print("AI response: ", ai_response)
            st.session_state.messages.append({"role": "assistant", "content": ai_response})
    else:
        with st.spinner(texts["generating_spinner"]):
            # Create event loop and run async function
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            ai_response = loop.run_until_complete(generate_answer(question, results, use_online_search=use_online_search, language=language))
            loop.close()
            
            print("AI response: ", ai_response)
            st.session_state.messages.append({"role": "assistant", "content": ai_response})

def setup_chat_interface():
    # Ensure language state exists - default to English
    if "language" not in st.session_state:
        st.session_state.language = "en"
    
    # Debug: Print current language
    print(f"Current language: {st.session_state.language}")
    
    # Get current language texts
    texts = UI_TEXTS[st.session_state.language]
    
    # Create header with title and language indicator
    col1, col2 = st.columns([4, 1])
    with col1:
        st.title(texts["title"])
        st.caption(texts["caption"])
   

    # Initialize session state for showing suggested questions
    if "show_suggested_questions" not in st.session_state:
        st.session_state.show_suggested_questions = True

    # Add suggested questions only if they should be shown
    if st.session_state.show_suggested_questions:
        st.subheader(texts["suggested_questions_title"])
        col1, col2 = st.columns(2)
        
        # Get suggested questions for current language
        suggested_questions = texts["suggested_questions"]
        
        with col1:
            for i in range(2):
                button_text, question = suggested_questions[i]
                if st.button(button_text, use_container_width=True):
                    st.session_state.show_suggested_questions = False  # Hide questions
                    print(f"Suggested question clicked: {question} in language: {st.session_state.language}")
                    run_async_function(handle_suggested_question, question)
                    st.rerun()
        
        with col2:
            for i in range(2, 4):
                button_text, question = suggested_questions[i]
                if st.button(button_text, use_container_width=True):
                    st.session_state.show_suggested_questions = False  # Hide questions
                    print(f"Suggested question clicked: {question} in language: {st.session_state.language}")
                    run_async_function(handle_suggested_question, question)
                    st.rerun()

    # Initialize or update messages with current language welcome message
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": texts["welcome_message"]}]
    else:
        # Update the welcome message if it's the first message and language changed
        if len(st.session_state.messages) == 1 and st.session_state.messages[0]["role"] == "assistant":
            # Check if the current welcome message doesn't match the current language
            current_welcome = st.session_state.messages[0]["content"]
            expected_welcome = texts["welcome_message"]
            if current_welcome != expected_welcome:
                st.session_state.messages[0]["content"] = expected_welcome

    # Display chat messages
    for i, msg in enumerate(st.session_state.messages):
        role = "assistant" if msg["role"] == "assistant" else "human"
        
        if role == "assistant":
            # For assistant messages, create a container with text and audio button
            with st.container():
                col1, col2 = st.columns([6, 1])
                with col1:
                    st.chat_message(role).write(msg["content"])
                with col2:
                    # Audio button for assistant messages
                    if st.button("🔊", key=f"audio_{i}", help=texts["audio_button_help"]):
                        audio_file = text_to_speech(msg["content"], st.session_state.language)
                        if audio_file:
                            # Create hidden audio element with autoplay
                            audio_html = f"""
                            <audio autoplay style="display: none;">
                                <source src="data:audio/mp3;base64,{base64.b64encode(open(audio_file, 'rb').read()).decode()}" type="audio/mp3">
                                Your browser does not support the audio element.
                            </audio>
                            """
                            st.markdown(audio_html, unsafe_allow_html=True)
                            # Clean up the temporary file
                            try:
                                os.unlink(audio_file)
                            except:
                                pass
        else:
            # For human messages, display normally
            st.chat_message(role).write(msg["content"])

    # Create a simple two-column layout for input methods
    # Remove voice input column, keep only text input
    prompt = st.chat_input(texts["chat_input_placeholder"])
    if prompt:
        st.session_state.show_suggested_questions = False  # Hide questions when user types
        print(f"User input: {prompt} in language: {st.session_state.language}")
        return prompt
    return None

# === XỬ LÝ TIN NHẮN NGƯỜI DÙNG ===

async def process_user_question(prompt):
    """Process user question and generate AI response"""
    # Add user message immediately
    st.session_state.messages.append({"role": "human", "content": prompt})

    # Get online search setting and language
    use_online_search = getattr(st.session_state, 'online_search_enabled', False)
    language = st.session_state.language
    texts = UI_TEXTS[language]

    print(f"process_user_question - Language: {language}, Prompt: {prompt}")

    # Initialize results variable
    results = None

    # Only search local vector store if online search is disabled
    if not use_online_search:
        with st.spinner(texts["searching_spinner"]):
            # Search using the text directly
            results = search_vector_store(prompt)
            print("PROMPT: ", prompt)
            print("RESULTS: ", results)
    else:
        # Skip local search when online search is enabled
        print("PROMPT: ", prompt)
        print("Online search enabled - skipping local vector store search")

    # Generate AI response
    if use_online_search:
        with st.spinner(texts["generating_online_spinner"]):
            ai_response = await generate_answer(prompt, results, use_online_search=use_online_search, language=language)
            print("AI response: ", ai_response)
            st.session_state.messages.append({"role": "assistant", "content": ai_response})
    else:
        with st.spinner(texts["generating_spinner"]):
            ai_response = await generate_answer(prompt, results, use_online_search=use_online_search, language=language)
            print("AI response: ", ai_response)
            st.session_state.messages.append({"role": "assistant", "content": ai_response})

def run_async_function(func, *args):
    """Helper function to run async functions in Streamlit"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = loop.run_until_complete(func(*args))
        return result
    finally:
        loop.close()

# === HÀM CHÍNH ===

def main():
    initialize_app()
    data_source, pdf_text = setup_sidebar()
    prompt = setup_chat_interface()
    
    # Handle text input
    if prompt:
        run_async_function(process_user_question, prompt)
        st.rerun()  # Rerun to update the UI after processing


# Chạy ứng dụng
if __name__ == "__main__":
    main()

# streamlit run streamlit_app.py