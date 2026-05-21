# модуль для работы с ОС
import os
# стандартный модуль Python, здесь нужен для удаления старой БД
import shutil
# DirectoryLoader - ищет в папке файл, TextLoader - читает текст из файла
from langchain_community.document_loaders import DirectoryLoader, TextLoader
# RecursiveCharacterTextSplitter - режет текст на чанки
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Document - специальный пустой бланк от LangChain, в него програ записывает прочитанный текст и служебную инфу о нем
from langchain_core.documents import Document
# наша векторная БД
from langchain_chroma import Chroma
# наш бесплатный переводчик
from langchain_huggingface import HuggingFaceEmbeddings

# Константы путей к файлу с регламентом банка и к нашей векторной БД
DATA_PATH = "fintech_data"
CHROMA_PATH = "chroma_db"

# функция загрузки и четния документа
def load_documents():
    """Загрузка текстовых файлов из папки fintech_data"""
    # говорим: "иди в папку fintech_data, ищи там файлы только с расширением .md и читай их как обычный текст
    loader = DirectoryLoader(DATA_PATH, glob='*.md', loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    # запускаем сканер
    documents = loader.load()
    # возвращаем список документов (у нас будет список с 1-м элементом)
    return documents

# функция нарезки текста на чанки, принимает на вход список документов
def split_text(documents: list[Document]):
    """Нарезка документов на небольшие смысловые чанки с перекрытием"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,       # максимальный размер кусочка в символах
        chunk_overlap=150,    # нахлест соседних фрагментов для сохранения контекста (конец первого чанка и начало второго частично дублируются)
        length_function=len,  # говорим программе считать стандартным способом - посимвольно
        add_start_index=True  # записывает в метаданные позицию начала чанка
    )
    chunks = text_splitter.split_documents(documents)
    print(f" Нарезано документов: {len(documents)} -> Получено чанков: {len(chunks)}")
    # в результате список чанков
    return chunks

# фукнция сохранения в БД векторного представления наших чанков
def save_to_chroma(chunks: list):
    """Превращение текста в векторы и сохранение в базу данных Chroma"""
    # Очищаем старую базу перед перезаписью, чтобы избежать дубликатов
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # Инициализируем бесплатную локальную модель эмбеддингов
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3" # это мультиязычная модель
    )

    # Создаем базу данных Chroma и физически записываем файлы на диск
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
