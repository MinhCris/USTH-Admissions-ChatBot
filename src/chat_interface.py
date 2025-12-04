import google.generativeai as genai
import os
import json
from database import search_embeddings
from dotenv import load_dotenv

load_dotenv()
# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def load_conversation(session_id):
    file_path = f"data/sessions/{session_id}.json"
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_conversation(session_id, conversation):
    os.makedirs("data/sessions", exist_ok=True)
    file_path = f"data/sessions/{session_id}.json"
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(conversation, f, ensure_ascii=False, indent=4)

def create_embedding(text):
    embedding_model = genai.get_model('embedding-001')
    result = embedding_model.embed_content(text)
    return result['embedding']

async def generate_answer_stream(question, session_id=None, model_name="gemini-2.0-flash-lite"):
    conversation = load_conversation(session_id) if session_id else []
    
    # Get relevant context
    query_embedding = create_embedding(question)
    search_results = search_embeddings(query_embedding, top_k=5)
    context = "\n".join(f"Document ID: {result.id}" for result in search_results)
    
    # Initialize model and generate response
    model = genai.GenerativeModel(model_name)
    chat = model.start_chat(history=conversation)
    
    response = chat.send_message(f"{question}\nContext:\n{context}", stream=True)
    assistant_reply = ""
    
    for chunk in response:
        if chunk.text:
            assistant_reply += chunk.text
            yield f"data: {chunk.text}\n\n"
    
    # Save conversation if session exists
    if session_id:
        conversation.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_reply}
        ])
        save_conversation(session_id, conversation)

async def generate_answer(question, search_results=None, session_id=None, model_name="gemini-2.0-flash-lite"):
    conversation = load_conversation(session_id) if session_id else []
    
    # Get relevant context if search_results not provided
    if search_results is None:
        query_embedding = create_embedding(question)
        search_results = search_embeddings(query_embedding, top_k=5)
    
    # Format context from search results
    context = "\n".join(f"=============== {result}" for result in search_results)
    
    # Initialize model and generate response
    model = genai.GenerativeModel(model_name)
    chat = model.start_chat(history=conversation)
    print("CONTEXT: ", context)
    response = chat.send_message(
        f"Dựa vào kết quả truy vấn tài liệu dưới đây để trả lời câu hỏi của người dùng. \nThông tin tài liệu: {context}\n\nCâu hỏi: {question}"
    )
    assistant_reply = response.text
    
    # Save conversation if session exists
    if session_id:
        conversation.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_reply}
        ])
        save_conversation(session_id, conversation)
    
    return assistant_reply

    
