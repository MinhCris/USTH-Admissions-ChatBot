# USTH AI Assistant

A Retrieval-Augmented Generation (RAG) chatbot for the University of Science and Technology of Hanoi (USTH).

## Features
- Chatbot with up-to-date information about USTH
- **Language switching** between English and Vietnamese
- Online and offline (vector database) search
- PDF and website ingestion for knowledge base
- Text-to-speech for assistant responses (supports both languages)
- Streamlit web interface

## Installation
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up environment variables in a `.env` file (see `.env.example` if available)

## Usage
- To run the Streamlit app:
  ```bash
  streamlit run src/streamlit_app.py
  ```

## Features
- **Language Support**: Switch between English and Vietnamese using the language selector in the sidebar
- **Online Search**: Enable real-time internet search for the most current information
- **Document Upload**: Upload PDF files or crawl websites to add to the knowledge base
- **Text-to-Speech**: Listen to AI responses in the selected language

## Notes

- Make sure to provide the required API keys in your `.env` file for Tavily, OpenAI, and Google Gemini if using online search or LLM features.

## Project Structure
- `src/streamlit_app.py`: Main Streamlit UI with language switching
- `src/chat_interface.py`: Chat logic and LLM integration with multi-language support
- `src/tavily_search.py`: Online search integration
- `src/search_embeddings.py`, `src/database.py`: Vector database and search
- `src/process_data.py`, `src/crawl.py`: Data ingestion utilities
