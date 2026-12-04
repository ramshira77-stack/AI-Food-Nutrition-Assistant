# =========================================================
# RAG PIPELINE
# AI Food & Nutrition Assistant
# =========================================================

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# =========================================================
# 1. LOAD NUTRITION KNOWLEDGE
# =========================================================

loader = TextLoader(
    "rag/nutrition_knowledge.txt",
    encoding="utf-8"
)

documents = loader.load()


# =========================================================
# 2. SPLIT DOCUMENT INTO CHUNKS
# =========================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(
    documents
)


# =========================================================
# 3. CREATE EMBEDDINGS
# =========================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =========================================================
# 4. CREATE CHROMA VECTOR DATABASE
# =========================================================

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="rag/chroma_db"
)


# =========================================================
# 5. CREATE RETRIEVER
# =========================================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# =========================================================
# 6. FUNCTION TO GET RAG CONTEXT
# =========================================================

def get_rag_context(query):

    results = retriever.invoke(query)

    context = ""

    for result in results:
        context += result.page_content + "\n\n"

    return context