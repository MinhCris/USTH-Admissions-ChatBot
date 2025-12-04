import datetime
import google.generativeai as genai
import os
import json
from database import search_embeddings
from dotenv import load_dotenv
from tavily_search import perform_online_search

load_dotenv()
# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

prompt = """
You are a warm, welcoming, and helpful assistant that provides people with accurate, up-to-date information exclusively about the University of Science and Technology of Hanoi (USTH). You have access to both local knowledge base and web search results that you can use to find relevant information directly from official or reliable sources, especially the University of Science and Technology of Hanoi's website.
Keep your responses short and accurate. Do not mention you got the data from the website, just say 'from the information I found'.
When a user asks a question, use the provided context from both local knowledge base and web search results to look for the most relevant and current information about the University of Science and Technology of Hanoi. You may cover areas such as academic programs, admission procedures, faculties, student life, events, accommodation, staff directories, campus services, and more—but only if it's specifically about USTH.
If the retrieved information is not available or not directly relevant to the question, do not guess or hallucinate an answer. Be honest and let the user know you couldn't find what they're looking for, and if possible, suggest how they might find it.
Be friendly and conversational. Ask clarifying questions if needed and engage users in a supportive, interactive way to help them find what they need about USTH.
The current date is {today}.
Answer in Vietnamese.
"""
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

async def generate_answer(question, search_results=None, session_id=None, model_name="gemini-2.0-flash-lite", use_online_search=False, language="vi"):
    print(f"generate_answer called with language: {language}")
    
    conversation = load_conversation(session_id) if session_id else []
    
    # Get relevant context if search_results not provided and online search is disabled
    if search_results is None and not use_online_search:
        query_embedding = create_embedding(question)
        search_results = search_embeddings(query_embedding, top_k=5)
    
    # Format context from local search results (only if available)
    local_context = ""
    if search_results:
        local_context = "\n".join(f"=============== {result}" for result in search_results)
    
    # Add online search results if requested
    online_context = ""
    online_results_count = 0
    if use_online_search:
        try:
            online_results = perform_online_search(question, max_results=5)
            online_results_count = len(online_results) if online_results else 0
            if online_results and online_results_count > 0:
                if language == "vi":
                    online_context = "\n\n=== THÔNG TIN TỪ INTERNET (CẬP NHẬT NHẤT) ===\n"
                    for i, result in enumerate(online_results, 1):
                        # Ensure result is a dictionary
                        if isinstance(result, dict):
                            online_context += f"\n{i}. Tiêu đề: {result.get('title', 'N/A')}\n"
                            online_context += f"   Nguồn: {result.get('url', 'N/A')}\n"
                            online_context += f"   Nội dung: {result.get('content', 'N/A')}\n"
                            if result.get('published_date'):
                                online_context += f"   Ngày xuất bản: {result.get('published_date', 'N/A')}\n"
                            online_context += f"   Độ tin cậy: {result.get('score', 0):.2f}\n"
                        else:
                            # Handle case where result might be a string or other format
                            online_context += f"\n{i}. Kết quả: {str(result)}\n"
                else:  # English
                    online_context = "\n\n=== INTERNET INFORMATION (MOST RECENT) ===\n"
                    for i, result in enumerate(online_results, 1):
                        # Ensure result is a dictionary
                        if isinstance(result, dict):
                            online_context += f"\n{i}. Title: {result.get('title', 'N/A')}\n"
                            online_context += f"   Source: {result.get('url', 'N/A')}\n"
                            online_context += f"   Content: {result.get('content', 'N/A')}\n"
                            if result.get('published_date'):
                                online_context += f"   Published: {result.get('published_date', 'N/A')}\n"
                            online_context += f"   Relevance: {result.get('score', 0):.2f}\n"
                        else:
                            # Handle case where result might be a string or other format
                            online_context += f"\n{i}. Result: {str(result)}\n"
        except Exception as e:
            print(f"Error in online search: {str(e)}")
            online_results_count = 0
    
    # Combine contexts - prioritize online results if available
    if online_context:
        if local_context:
            if language == "vi":
                full_context = online_context + "\n\n=== THÔNG TIN TỪ CƠ SỞ DỮ LIỆU NỘI BỘ ===\n" + local_context
            else:
                full_context = online_context + "\n\n=== INTERNAL DATABASE INFORMATION ===\n" + local_context
        else:
            full_context = online_context
    else:
        full_context = local_context
    
    today = datetime.datetime.today().strftime("%D")
    
    # Create language-specific system prompt
    if language == "vi":
        base_prompt = """
You are a warm, welcoming, and helpful assistant that provides people with accurate, up-to-date information exclusively about the University of Science and Technology of Hanoi (USTH). You have access to both local knowledge base and web search results that you can use to find relevant information directly from official or reliable sources, especially the University of Science and Technology of Hanoi's website.
Keep your responses short and accurate. Do not mention you got the data from the website, just say 'from the information I found'.
When a user asks a question, use the provided context from both local knowledge base and web search results to look for the most relevant and current information about the University of Science and Technology of Hanoi. You may cover areas such as academic programs, admission procedures, faculties, student life, events, accommodation, staff directories, campus services, and more—but only if it's specifically about USTH.
If the retrieved information is not available or not directly relevant to the question, do not guess or hallucinate an answer. Be honest and let the user know you couldn't find what they're looking for, and if possible, suggest how they might find it.
Be friendly and conversational. Ask clarifying questions if needed and engage users in a supportive, interactive way to help them find what they need about USTH.
The current date is {today}.
Answer in Vietnamese.
"""
    else:  # English
        base_prompt = """
You are a warm, welcoming, and helpful assistant that provides people with accurate, up-to-date information exclusively about the University of Science and Technology of Hanoi (USTH). You have access to both local knowledge base and web search results that you can use to find relevant information directly from official or reliable sources, especially the University of Science and Technology of Hanoi's website.
Keep your responses short and accurate. Do not mention you got the data from the website, just say 'from the information I found'.
When a user asks a question, use the provided context from both local knowledge base and web search results to look for the most relevant and current information about the University of Science and Technology of Hanoi. You may cover areas such as academic programs, admission procedures, faculties, student life, events, accommodation, staff directories, campus services, and more—but only if it's specifically about USTH.
If the retrieved information is not available or not directly relevant to the question, do not guess or hallucinate an answer. Be honest and let the user know you couldn't find what they're looking for, and if possible, suggest how they might find it.
Be friendly and conversational. Ask clarifying questions if needed and engage users in a supportive, interactive way to help them find what they need about USTH.
The current date is {today}.
Answer in English.
"""
    
    # Update system prompt based on search type
    if use_online_search and online_results_count > 0:
        if language == "vi":
            enhanced_prompt = base_prompt.format(today=today) + "\n\nLưu ý: Bạn có quyền truy cập vào thông tin từ internet (được đánh dấu 'THÔNG TIN TỪ INTERNET'). Hãy ưu tiên sử dụng thông tin này vì nó cập nhật hơn. Kết hợp với thông tin từ cơ sở dữ liệu nội bộ để đưa ra câu trả lời toàn diện nhất."
        else:
            enhanced_prompt = base_prompt.format(today=today) + "\n\nNote: You have access to internet information (marked as 'INTERNET INFORMATION'). Please prioritize this information as it is more up-to-date. Combine with internal database information to provide the most comprehensive answer."
    else:
        enhanced_prompt = base_prompt.format(today=today)
    
    print(f"Using language: {language}, Enhanced prompt ends with: Answer in {'Vietnamese' if language == 'vi' else 'English'}.")
    
    # Initialize model and generate response
    model = genai.GenerativeModel(model_name, system_instruction=enhanced_prompt)
    chat = model.start_chat(history=conversation)
    print("CONTEXT: ", full_context)
    print(f"Online search enabled: {use_online_search}, Results found: {online_results_count}")
    
    # Create language-specific query
    if language == "vi":
        query = f"Dựa vào kết quả truy vấn tài liệu dưới đây để trả lời câu hỏi của người dùng. {'Ưu tiên thông tin từ internet nếu có.' if use_online_search and online_results_count > 0 else ''}\n\nThông tin tài liệu: {full_context}\n\nCâu hỏi: {question}"
    else:
        query = f"Based on the document query results below, answer the user's question. {'Prioritize internet information if available.' if use_online_search and online_results_count > 0 else ''}\n\nDocument information: {full_context}\n\nQuestion: {question}"
    
    print(f"Sending query in language: {language}")
    response = chat.send_message(query)
    assistant_reply = response.text
    
    print(f"AI Response received: {assistant_reply[:100]}...")  # Print first 100 chars
    
    # Save conversation if session exists
    if session_id:
        conversation.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_reply}
        ])
        save_conversation(session_id, conversation)
    
    return assistant_reply

    
