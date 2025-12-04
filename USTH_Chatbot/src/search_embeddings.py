import google.generativeai as genai
from langchain_milvus import Milvus
from langchain.schema import Document
from langchain_community.vectorstores import FAISS, Chroma
import os
from dotenv import load_dotenv
from typing import Literal, Union

load_dotenv()

# Configuration constants
DEFAULT_COLLECTION_NAME = "school_data"
DEFAULT_PERSIST_DIRECTORY = "./vector_db"
DEFAULT_DB_TYPE = "chroma"

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class GeminiEmbeddings:
    def __init__(self):
        self.model = "models/embedding-001"
    
    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            embedding = genai.embed_content(
                model=self.model,
                content=text,
                task_type="retrieval_document"
            )
            embeddings.append(embedding["embedding"])
        return embeddings
    
    def embed_query(self, text):
        embedding = genai.embed_content(
            model=self.model,
            content=text,
            task_type="retrieval_query"
        )
        return embedding["embedding"]

def get_vector_store(
    db_type: Literal["milvus", "faiss", "chroma"] = DEFAULT_DB_TYPE,
    URI_link: str = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY
) -> Union[Milvus, FAISS, Chroma]:
    """
    Get a vector store instance based on the specified database type.
    
    Args:
        db_type: Type of vector database to use ("milvus", "faiss", or "chroma")
        URI_link: Connection URI for Milvus (only needed for Milvus)
        collection_name: Name of the collection/namespace
        persist_directory: Directory to persist the vector store (for FAISS and Chroma)
    
    Returns:
        Vector store instance
    """
    embeddings = GeminiEmbeddings()
    
    # Create persist directory if it doesn't exist
    if db_type in ["faiss", "chroma"]:
        os.makedirs(persist_directory, exist_ok=True)
    
    if db_type == "milvus":
        if not URI_link:
            raise ValueError("URI_link is required for Milvus database")
        return Milvus(
            embedding_function=embeddings,
            connection_args={"uri": URI_link},
            collection_name=collection_name
        )
    elif db_type == "faiss":
        return FAISS(
            embedding_function=embeddings,
            index_name=collection_name,
            persist_directory=persist_directory
        )
    elif db_type == "chroma":
        return Chroma(
            embedding_function=embeddings,
            collection_name=collection_name,
            persist_directory=persist_directory
        )
    else:
        raise ValueError(f"Unsupported database type: {db_type}")

def search_vector_store(
    query_text: str,
    db_type: Literal["milvus", "faiss", "chroma"] = DEFAULT_DB_TYPE,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 5,
    URI_link: str = None,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY
):
    """
    Perform a search using the specified vector database.
    """
    vectorstore = get_vector_store(
        db_type=db_type,
        URI_link=URI_link,
        collection_name=collection_name,
        persist_directory=persist_directory
    )
    print("vectorstore", vectorstore)
    results = vectorstore.similarity_search(query_text, k=top_k)
    return results

def seed_vector_store(
    documents: list,
    db_type: Literal["milvus", "faiss", "chroma"] = DEFAULT_DB_TYPE,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    URI_link: str = None,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY
):
    """
    Seed documents into the specified vector database.
    """
    embeddings = GeminiEmbeddings()
    
    # Create persist directory if it doesn't exist
    if db_type in ["faiss", "chroma"]:
        os.makedirs(persist_directory, exist_ok=True)
    
    docs = [Document(
        page_content=doc.page_content,
        metadata=doc.metadata
    ) for doc in documents]
    
    if db_type == "milvus":
        if not URI_link:
            raise ValueError("URI_link is required for Milvus database")
        vectorstore = Milvus.from_documents(
            docs,
            embeddings,
            collection_name=collection_name,
            connection_args={"uri": URI_link},
        )
    elif db_type == "faiss":
        vectorstore = FAISS.from_documents(
            docs,
            embeddings,
            index_name=collection_name,
            persist_directory=persist_directory
        )
    elif db_type == "chroma":
        vectorstore = Chroma.from_documents(
            docs,
            embeddings,
            collection_name=collection_name,
            persist_directory=persist_directory
        )
    else:
        raise ValueError(f"Unsupported database type: {db_type}")
    
    print(f"Successfully seeded {len(documents)} documents to {db_type}")
    return vectorstore

def main():
    # Example usage
    query_text = "Example query"
    results = search_vector_store(query_text)
    print(f"Top results: {results}")
    pass

if __name__ == "__main__":
    main()
