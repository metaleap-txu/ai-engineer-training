import os
from typing import Callable, List
from llama_index.core import Settings
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.schema import Document, BaseNode
from llama_index.core.node_parser import TokenTextSplitter, SentenceSplitter, SentenceWindowNodeParser
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

# Config logging
import logging
import sys
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logging.getLogger("llama_index").addHandler(logging.StreamHandler(stream=sys.stdout))

load_dotenv()

def configure_settings() -> None:
    """
    Configure global LlamaIndex settings for LLM and embedding models.
    
    Sets up the language model (GPT-4o-mini) and embedding model (text-embedding-3-small)
    using OpenAI-compatible API endpoints. Environment variables OPENAI_API_KEY and
    OPENAI_API_BASE must be set for proper authentication.
    
    Returns:
        None
        
    Raises:
        ValueError: If required environment variables are not set
    """
    Settings.llm = OpenAILike(
        model="gpt-4o-mini",
        is_chat_model=True
    )

    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY"),
        api_base=os.getenv("OPENAI_API_BASE"),
    )


def build_nodes(documents: List[Document]) -> List[BaseNode]:
    """
    Split documents into nodes using token-based text splitting.
    
    Uses TokenTextSplitter to break documents into chunks based on token count.
    This method preserves exact token boundaries but may split words or sentences
    in the middle, which can affect semantic coherence.
    
    Args:
        documents: List of Document objects to be split into nodes
        
    Returns:
        List[BaseNode]: List of text nodes with 200 tokens per chunk and 10 token overlap
        
    Note:
        - Chunk size: 200 tokens
        - Overlap: 10 tokens (5% overlap)
        - Separator: Newline character
    """
    splitter = TokenTextSplitter(
        chunk_size=200,
        chunk_overlap=10,
        separator="\n"
    )
    return splitter.get_nodes_from_documents(documents)

def build_sentence_nodes(documents: List[Document]) -> List[BaseNode]:
    """
    Split documents into nodes using sentence-aware text splitting.
    
    Uses SentenceSplitter to break documents into chunks while preserving sentence
    boundaries. This method maintains better semantic coherence compared to token-based
    splitting by avoiding mid-sentence breaks.
    
    Args:
        documents: List of Document objects to be split into nodes
        
    Returns:
        List[BaseNode]: List of text nodes with sentence-aware chunking
        
    Note:
        - Chunk size: 200 tokens
        - Overlap: 10 tokens (5% overlap)
        - Separator: Newline character
        - Preserves sentence boundaries for better semantic coherence
    """
    splitter = SentenceSplitter(
        chunk_size=200,
        chunk_overlap=10,
        separator="\n"
    )
    return splitter.get_nodes_from_documents(documents)

def build_sentence_window_nodes(documents: List[Document]) -> List[BaseNode]:
    """
    Split documents into nodes using sentence window parsing.
    
    Uses SentenceWindowNodeParser to create overlapping sentence windows that provide
    better context for retrieval. Each node contains a central sentence surrounded by
    context sentences, improving answer quality for questions that span multiple sentences.
    
    Args:
        documents: List of Document objects to be split into nodes
        
    Returns:
        List[BaseNode]: List of text nodes with sentence window context
        
    Note:
        - Window size: 3 sentences (1 central + 1 before + 1 after)
        - Window metadata key: "window"
        - Original text metadata key: "original_text"
        - Provides better context for cross-sentence queries
    """
    splitter = SentenceWindowNodeParser(
        window_size=3,
        window_metadata_key="window",
        original_text_metadata_key="original_text"
    )
    return splitter.get_nodes_from_documents(documents)


def get_documents(data_dir: str = "data") -> List[Document]:
    """
    Load documents from a directory using SimpleDirectoryReader.
    
    Reads all supported file types from the specified directory and converts them
    into Document objects. Supports various file formats including text, PDF, and
    other document types supported by LlamaIndex.
    
    Args:
        data_dir: Path to directory containing documents to load
        
    Returns:
        List[Document]: List of Document objects loaded from the directory
        
    Note:
        - Default directory: "data"
        - Automatically detects and loads supported file formats
        - Each file becomes a separate Document object
    """
    return SimpleDirectoryReader(data_dir).load_data()


def run_query_over_nodes(build_fn: Callable[[List[Document]], List[BaseNode]],
                         documents: List[Document],
                         prompt: str) -> str:
    """
    Execute a query over documents using a specified node building strategy.
    
    This function provides a unified interface for running queries with different
    chunking strategies. It builds nodes from documents, creates a vector index,
    and executes the query to return a response.
    
    Args:
        build_fn: Function that converts documents to nodes (e.g., build_nodes, 
                 build_sentence_nodes, build_sentence_window_nodes)
        documents: List of Document objects to query over
        prompt: Query string to execute against the documents
        
    Returns:
        str: Response from the query engine as a string
        
    Note:
        - Uses the global Settings for LLM and embedding models
        - Creates a new VectorStoreIndex for each query
        - Returns the raw string response from the query engine
    """
    nodes = build_fn(documents)
    index = VectorStoreIndex(nodes)
    response = index.as_query_engine().query(prompt)
    return str(response)


def main() -> None:
    """
    Main function to demonstrate different chunking strategies for document retrieval.
    
    This function loads documents, configures the LLM and embedding settings, and
    runs the same query using three different chunking strategies to compare their
    performance and output quality.
    
    The three strategies tested are:
    1. Token-based splitting: Splits text by token count
    2. Sentence-based splitting: Preserves sentence boundaries
    3. Sentence window splitting: Uses overlapping sentence windows for context
    
    Returns:
        None
        
    Note:
        - Loads documents from "data" directory
        - Uses a fixed prompt about earthquakes
        - Prints results for each strategy for comparison
        - Demonstrates the impact of different chunking approaches on RAG quality
    """
    configure_settings()
    documents = get_documents("data")
    prompt = "What is earthquake, answer in 50 words"

    strategies: List[tuple[str, Callable[[List[Document]], List[BaseNode]]]] = [
        ("token", build_nodes),
        ("sentence", build_sentence_nodes),
        ("sentence_window", build_sentence_window_nodes),
    ]

    for name, builder in strategies:
        print(f"\n--- Strategy: {name} ---")
        print(run_query_over_nodes(builder, documents, prompt))

if __name__ == "__main__":
    main()
