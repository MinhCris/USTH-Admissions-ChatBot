import os
import json
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from dotenv import load_dotenv
from uuid import uuid4
from search_embeddings import seed_vector_store

load_dotenv()


def load_data_from_local(filename: str, directory: str) -> list:
    file_path = os.path.join(directory, filename)
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    print(f'Data loaded from {file_path}')
    return data


def seed_documents(documents: list, db_type: str = "chroma", collection_name: str = "school_data", URI_link: str = None):
    """
    Seed documents into the specified vector database.
    
    Args:
        documents: List of documents to seed
        db_type: Type of vector database to use ("milvus", "faiss", or "chroma")
        collection_name: Name of the collection/namespace
        URI_link: Connection URI for Milvus (only needed for Milvus)
    """
    # Convert documents to the required format
    docs = [
        Document(
            page_content=doc.get('page_content', ''),
            metadata={
                'source': doc['metadata'].get('source', ''),
                'title': doc['metadata'].get('title', ''),
                'description': doc['metadata'].get('description', ''),
            }
        )
        for doc in documents
    ]

    print('documents: ', docs)

    # Seed the documents into the vector store
    vectorstore = seed_vector_store(
        documents=docs,
        db_type=db_type,
        collection_name=collection_name,
        URI_link=URI_link
    )
    print('vector store: ', vectorstore)
    return vectorstore


def main():
    # Load data from local JSON file
    all_documents = load_data_from_local('ctu_data.json', 'data')

    # Seed documents into the vector store (default to Chroma)
    seed_documents(all_documents)


if __name__ == "__main__":
    main()
