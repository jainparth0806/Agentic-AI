from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_classic.chains.qa_with_sources import vector_db
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from numpy.ma.core import ids

load_dotenv()

CHUNK_SIZE=500
COLLECTION_NAME="real_estate"
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
VECTORSTORE_DIR= Path(__file__).parent / "resources/vectorstore"

llm = None
vector_store = None

def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.9, max_tokens=500)

    if vector_store is None:
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code":True}
        )

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=ef,
            persist_directory=str(VECTORSTORE_DIR)
        )

def process_urls(urls):
    """
    This function scraps data from a url and stores it in a vector db
    :param urls: input urls
    :return:
    """
    print("Initialize components")
    initialize_components()
    vector_store.reset_collection()

    print("Scraping data")
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    print("Split data")
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE
    )

    docs = text_splitter.split_documents(data)

    print("Save data")
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(docs, ids=uuids)


if __name__=="__main__":
    urls = [
        "https://www.cnbc.com/2024/12/21/how-the-federal-reserves-rate-policy-affects-mortgages.html",
        "https://www.cnbc.com/2024/12/20/why-mortgage-rates-jumped-despite-fed-interest-rate-cut.html"
    ]

    process_urls(urls)

    results = vector_store.similarity_search(
        "30 year mortage rate",
        k=2
    )

    print(results)