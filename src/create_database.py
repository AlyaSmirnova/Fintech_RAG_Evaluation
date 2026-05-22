import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


DATA_PATH = "fintech_data"
CHROMA_PATH = "chroma_db"


def load_documents():
    """Загрузка текстовых файлов из папки fintech_data"""
    loader = DirectoryLoader(DATA_PATH, glob='*.md', loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    documents = loader.load()
    return documents

def split_text(documents: list[Document]):
    """Нарезка документов на небольшие смысловые чанки с перекрытием"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
        length_function=len,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)
    print(f" Нарезано документов: {len(documents)} -> Получено чанков: {len(chunks)}")
    return chunks

def save_to_chroma(chunks: list):
    """Превращение текста в векторы и сохранение в базу данных Chroma"""
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3"
    )

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f" База данных успешно создана и сохранена в папку '{CHROMA_PATH}'.")


if __name__ == "__main__":
    print("🚀 Запуск процесса индексации документов Future Bank...")
    # 1. Считываем данные
    docs = load_documents()
    # 2. Нарезаем на чанки
    processed_chunks = split_text(docs)
    # 3. Сохраняем в ChromaDB
    save_to_chroma(processed_chunks)
    print(" Наполнение базы данных успешно завершено!")
