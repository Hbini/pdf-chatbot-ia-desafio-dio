#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDF Chatbot - DIO Challenge
Chatbot inteligente que responde perguntas com base em documentos PDF
Implementa processamento de linguagem natural (NLP), embeddings e busca semântica
"""

import os
import sys
from typing import List, Dict, Optional, Tuple
import logging

try:
    import PyPDF2
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings
    from langchain.vectorstores import FAISS
    from langchain.chains import RetrievalQA
    from langchain.llms import OpenAI
    import numpy as np
except ImportError as e:
    print(f"Erro ao importar dependências: {e}")
    print("Execute: pip install -r requirements.txt")
    sys.exit(1)

# Configuração de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFChatbot:
    """Classe principal para o chatbot PDF"""
    
    def __init__(self, pdf_path: Optional[str] = None, embedding_model: str = "huggingface"):
        """
        Inicializa o chatbot
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            embedding_model: Tipo de modelo de embedding ('openai' ou 'huggingface')
        """
        self.pdf_path = pdf_path
        self.embedding_model = embedding_model
        self.vectorstore = None
        self.retriever = None
        self.qa_chain = None
        self.documents = []
        
    def load_pdf(self, pdf_path: str) -> List[str]:
        """
        Carrega texto de um arquivo PDF
        
        Args:
            pdf_path: Caminho do arquivo PDF
            
        Returns:
            Lista com o conteúdo extraído do PDF
        """
        try:
            texts = []
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text:
                        texts.append(text)
            logger.info(f"PDF carregado com sucesso: {len(texts)} páginas")
            return texts
        except Exception as e:
            logger.error(f"Erro ao carregar PDF: {e}")
            return []
            
    def split_documents(self, texts: List[str], chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """
        Divide documentos em chunks menores
        
        Args:
            texts: Lista de textos
            chunk_size: Tamanho de cada chunk
            overlap: Sobreposição entre chunks
            
        Returns:
            Lista de chunks de texto
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap
        )
        chunks = []
        for text in texts:
            chunks.extend(splitter.split_text(text))
        logger.info(f"Documentos divididos em {len(chunks)} chunks")
        return chunks
        
    def create_embeddings(self, documents: List[str]) -> FAISS:
        """
        Cria embeddings e retorna um vectorstore FAISS
        
        Args:
            documents: Lista de documentos
            
        Returns:
            FAISS vectorstore
        """
        try:
            if self.embedding_model == "openai":
                embeddings = OpenAIEmbeddings()
            else:
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            
            vectorstore = FAISS.from_texts(documents, embeddings)
            logger.info(f"Embeddings criados com sucesso para {len(documents)} documentos")
            return vectorstore
        except Exception as e:
            logger.error(f"Erro ao criar embeddings: {e}")
            return None
            
    def setup_qa_chain(self) -> None:
        """
        Configura a cadeia de QA (Question Answering)
        """
        try:
            if self.vectorstore is None:
                logger.error("Vectorstore não foi inicializado")
                return
                
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=OpenAI(),
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True
            )
            logger.info("QA chain configurada com sucesso")
        except Exception as e:
            logger.error(f"Erro ao configurar QA chain: {e}")
            
    def ask_question(self, question: str) -> Dict[str, str]:
        """
        Responde uma pergunta baseada nos documentos
        
        Args:
            question: Pergunta do usuário
            
        Returns:
            Dicionário com resposta e documentos fonte
        """
        if self.qa_chain is None:
            return {"answer": "Sistema não foi inicializado corretamente"}
            
        try:
            result = self.qa_chain({"query": question})
            return result
        except Exception as e:
            logger.error(f"Erro ao processar pergunta: {e}")
            return {"answer": f"Erro ao processar pergunta: {e}"}
            
    def initialize_from_pdf(self, pdf_path: str) -> bool:
        """
        Inicializa o chatbot carregando um PDF
        
        Args:
            pdf_path: Caminho do arquivo PDF
            
        Returns:
            True se inicializado com sucesso
        """
        texts = self.load_pdf(pdf_path)
        if not texts:
            return False
            
        chunks = self.split_documents(texts)
        self.vectorstore = self.create_embeddings(chunks)
        
        if self.vectorstore is None:
            return False
            
        self.setup_qa_chain()
        return True

def main():
    """Função principal"""
    # Exemplo de uso
    chatbot = PDFChatbot(embedding_model="huggingface")
    
    # Carrega exemplo.txt como demonstração
    if os.path.exists("inputs/exemplo.txt"):
        with open("inputs/exemplo.txt", "r", encoding="utf-8") as f:
            content = f.read()
        logger.info(f"Arquivo de exemplo carregado: {len(content)} caracteres")
    
    print("\n=== PDF Chatbot DIO ===")
    print("Chatbot pronto para processar PDFs")
    print("Use a classe PDFChatbot para carregar e processar arquivos\n")

if __name__ == "__main__":
    main()
