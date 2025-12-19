# Tools for Implementing RAG

## Introduction to RAG

### What is RAG?

**Retrieval-Augmented Generation (RAG)** is an architecture that combines information retrieval with text generation using Large Language Models (LLMs). Instead of relying solely on the knowledge trained into the model, RAG enables:

- **Access to up-to-date information** without retraining the model
- **Reduce hallucinations** by grounding responses in real documents
- **Customize responses** with domain-specific knowledge
- **Cite sources** for greater transparency and reliability

### Why RAG?

Traditional LLMs have important limitations:

1. **Static knowledge**: They only know what they learned during training
2. **Hallucinations**: They can generate false information with confidence
3. **Lack of enterprise context**: They don't know internal organizational data
4. **No source citations**: Difficult to verify information

RAG solves these problems by **retrieving relevant documents first** and then **generating responses based on those documents**.

---

## RAG Pipeline Architecture

A typical RAG system consists of 5 main stages:

```
┌─────────────────┐
│  1. INGESTION   │  Document loading and processing
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  2. EMBEDDINGS  │  Text to vector conversion
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  3. VECTOR      │  Storage and semantic search
│     STORE       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  4. GENERATION  │  LLM generates response with context
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  5. EVALUATION  │  Quality and performance metrics
└─────────────────┘
```

---

## Quick Reference Table

| RAG Pipeline Stage | Azure AI Tool | Alternative Tool |
|-------------------|---------------|------------------|
| **Data Ingestion** | Azure Document Intelligence + Blob Storage | pdfplumber / unstructured |
| **Embeddings** | Azure OpenAI Embeddings | sentence-transformers |
| **Vector Store / Retriever** | Azure AI Search (Vector Search) | Pinecone / Chroma |
| **Generation** | Azure OpenAI (GPT-4 / GPT-4o) | OpenAI API / Ollama |
| **Evaluation** | Prompt Flow + Azure ML | Ragas |

---

## Stage 1: Data Ingestion

### Fundamental Concepts

**Data ingestion** is the process of loading, extracting, and preparing documents for processing. This stage is critical because:

- **Quality in = Quality out**: Poorly processed documents generate incorrect responses
- **Structure preservation**: Maintaining format, tables, metadata is essential
- **Intelligent chunking**: Splitting documents into retrievable fragments

### Common Challenges

1. **Diverse formats**: PDFs, Word, Excel, scanned images
2. **Complex layouts**: Tables, multiple columns, graphics
3. **Text in images**: Requires OCR (Optical Character Recognition)
4. **Chunk size**: Too small loses context, too large reduces precision

---

### Azure Tool: Azure Document Intelligence + Blob Storage

#### Key Features

- **High-quality OCR**: Extracts text from scanned documents
- **Layout understanding**: Detects tables, forms, structures
- **Pre-trained models**: Invoices, receipts, IDs
- **Native integration**: With Azure Storage and other services

#### Advantages

✅ Enterprise-level OCR and layout analysis  
✅ Specialized models for common documents  
✅ Automatic scalability  
✅ Built-in security and compliance  

#### Disadvantages

❌ Cost per processed page  
❌ Vendor lock-in with Azure  
❌ Requires credential configuration  

#### Code Example

```python
from azure.ai.formrecognizer import DocumentAnalysisClient
from azure.core.credentials import AzureKeyCredential
from azure.storage.blob import BlobServiceClient
import os

# Configuration
endpoint = os.environ["AZURE_FORM_RECOGNIZER_ENDPOINT"]
key = os.environ["AZURE_FORM_RECOGNIZER_KEY"]
storage_conn = os.environ["AZURE_STORAGE_CONNECTION_STRING"]

# Document Intelligence Client
doc_client = DocumentAnalysisClient(
    endpoint=endpoint, 
    credential=AzureKeyCredential(key)
)

# Blob Storage Client
blob_client = BlobServiceClient.from_connection_string(storage_conn)

def ingest_document_from_blob(container_name: str, blob_name: str):
    """
    Extracts text and structure from a document in Blob Storage
    """
    # Get blob URL
    blob_url = f"{blob_client.url}/{container_name}/{blob_name}"
    
    # Analyze document with layout model
    poller = doc_client.begin_analyze_document_from_url(
        "prebuilt-layout", 
        blob_url
    )
    result = poller.result()
    
    # Extract text by pages
    chunks = []
    for page in result.pages:
        page_text = ""
        for line in page.lines:
            page_text += line.content + "\n"
        
        chunks.append({
            "content": page_text,
            "metadata": {
                "page": page.page_number,
                "source": blob_name,
                "width": page.width,
                "height": page.height
            }
        })
    
    # Extract tables
    tables = []
    for table in result.tables:
        table_data = []
        for cell in table.cells:
            table_data.append({
                "row": cell.row_index,
                "col": cell.column_index,
                "content": cell.content
            })
        tables.append(table_data)
    
    return {
        "chunks": chunks,
        "tables": tables,
        "total_pages": len(result.pages)
    }

# Usage
result = ingest_document_from_blob("documents", "report_2024.pdf")
print(f"Processed {result['total_pages']} pages")
print(f"Generated {len(result['chunks'])} chunks")
```

---

### Alternative Tool: pdfplumber + unstructured

#### Key Features

- **Open-source**: Free and customizable
- **pdfplumber**: Excellent for PDFs with embedded text
- **unstructured**: Unified framework for multiple formats
- **Local execution**: No external service dependencies

#### Advantages

✅ Free with no usage limits  
✅ Local execution (privacy)  
✅ Highly customizable  
✅ Active community  

#### Disadvantages

❌ OCR requires additional dependencies (Tesseract)  
❌ Less accurate on complex layouts  
❌ Manual scalability  

#### Code Example

```python
import pdfplumber
from unstructured.partition.auto import partition
from typing import List, Dict

def ingest_with_pdfplumber(pdf_path: str, chunk_size: int = 1000) -> List[Dict]:
    """
    Extracts text from PDF using pdfplumber
    """
    chunks = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            # Extract text
            text = page.extract_text()
            
            # Extract tables
            tables = page.extract_tables()
            
            # Create text chunks
            if text:
                # Split into fixed-size chunks
                words = text.split()
                for i in range(0, len(words), chunk_size):
                    chunk_text = " ".join(words[i:i+chunk_size])
                    
                    chunks.append({
                        "content": chunk_text,
                        "metadata": {
                            "page": page_num,
                            "source": pdf_path,
                            "type": "text"
                        }
                    })
            
            # Add tables as separate chunks
            for table_idx, table in enumerate(tables):
                table_text = "\n".join([" | ".join(row) for row in table])
                chunks.append({
                    "content": table_text,
                    "metadata": {
                        "page": page_num,
                        "source": pdf_path,
                        "type": "table",
                        "table_index": table_idx
                    }
                })
    
    return chunks

def ingest_with_unstructured(file_path: str) -> List[Dict]:
    """
    Extracts content using unstructured (supports multiple formats)
    """
    # Automatically partition document
    elements = partition(filename=file_path)
    
    chunks = []
    for element in elements:
        chunks.append({
            "content": str(element),
            "metadata": {
                "type": element.category,
                "source": file_path
            }
        })
    
    return chunks

# Usage
chunks_pdfplumber = ingest_with_pdfplumber("document.pdf")
chunks_unstructured = ingest_with_unstructured("document.docx")

print(f"pdfplumber: {len(chunks_pdfplumber)} chunks")
print(f"unstructured: {len(chunks_unstructured)} chunks")
```

---

### Practical Comparison: Ingestion

| Aspect | Azure Document Intelligence | pdfplumber/unstructured |
|--------|----------------------------|------------------------|
| **OCR** | Excellent | Requires additional Tesseract |
| **Tables** | Accurate automatic detection | Good but requires tuning |
| **Formats** | PDF, images, Office | Very broad (20+ formats) |
| **Cost** | ~$1.50 per 1000 pages | Free |
| **Latency** | 2-5s per page | 0.5-2s per page |
| **Scalability** | Automatic | Manual |
| **Best for** | Complex documents, production | Prototyping, simple PDFs |

---

### Best Practices: Ingestion

1. **Intelligent chunking**: Use semantic separators (paragraphs, sections) instead of cutting by characters
2. **Preserve metadata**: Save page, source, date, document type
3. **Handle errors**: Some documents will fail, implement retries and logs
4. **Validation**: Verify that extracted text makes sense
5. **Cleanup**: Remove repetitive headers/footers, excessive line breaks

```python
def chunk_text_semantically(text: str, max_chunk_size: int = 1000) -> List[str]:
    """
    Splits text respecting semantic boundaries
    """
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        if len(current_chunk) + len(para) <= max_chunk_size:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks
```

---

## Stage 2: Embedding Generation

### Fundamental Concepts

**Embeddings** are vector representations of text that capture semantic meaning. In RAG:

- **Enable semantic search**: Find documents by meaning, not just keywords
- **Dense vectors**: Typically 768, 1536, or 3072 dimensions
- **Cosine similarity**: Measures how related two texts are

### How do they work?

```
Text: "The cat sleeps"
          ↓ Embedding model
Vector: [0.12, -0.45, 0.78, ..., 0.34]  (1536 dimensions)

Search:
Query: "Feline resting"
Query vector: [0.15, -0.43, 0.81, ..., 0.32]
Cosine similarity: 0.89 → High relevance
```

---

### Azure Tool: Azure OpenAI Embeddings

#### Key Features

- **text-embedding-3-small**: 1536 dims, fast, economical
- **text-embedding-3-large**: 3072 dims, maximum quality
- **text-embedding-ada-002**: Previous model, still valid
- **Multilingual**: Excellent support for multiple languages

#### Advantages

✅ State-of-the-art embedding quality  
✅ Same infrastructure as Azure OpenAI  
✅ Unified key management  
✅ Enterprise support  

#### Disadvantages

❌ Cost per processed token  
❌ Requires Azure connection  
❌ Rate limits depending on tier  

#### Code Example

```python
from openai import AzureOpenAI
import os
import numpy as np

# Configuration
client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2024-02-15-preview",
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"]
)

def generate_embeddings_azure(texts: List[str], model: str = "text-embedding-3-small"):
    """
    Generates embeddings using Azure OpenAI
    """
    embeddings = []
    
    # Process in batches for efficiency
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        
        response = client.embeddings.create(
            input=batch,
            model=model
        )
        
        batch_embeddings = [item.embedding for item in response.data]
        embeddings.extend(batch_embeddings)
    
    return embeddings

def calculate_similarity(embedding1: List[float], embedding2: List[float]) -> float:
    """
    Calculates cosine similarity between two embeddings
    """
    vec1 = np.array(embedding1)
    vec2 = np.array(embedding2)
    
    similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    return float(similarity)

# Usage
texts = [
    "Azure is a cloud computing platform",
    "Microsoft Azure offers cloud services",
    "Python is a programming language"
]

embeddings = generate_embeddings_azure(texts)

# Calculate similarity between first and second text
similarity = calculate_similarity(embeddings[0], embeddings[1])
print(f"Similarity between text 1 and 2: {similarity:.4f}")  # ~0.85

similarity2 = calculate_similarity(embeddings[0], embeddings[2])
print(f"Similarity between text 1 and 3: {similarity2:.4f}")  # ~0.35
```

---

### Alternative Tool: sentence-transformers

#### Key Features

- **Hugging Face**: Hundreds of available models
- **Local execution**: CPU or GPU
- **Specialized models**: By language, domain, task
- **Popular models**: all-MiniLM-L6-v2, paraphrase-multilingual

#### Advantages

✅ Completely free  
✅ Total privacy (local)  
✅ No rate limits  
✅ Specialized models available  

#### Disadvantages

❌ Quality generally inferior to OpenAI  
❌ Requires GPU for optimal speed  
❌ More complex to scale  

#### Code Example

```python
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List

class LocalEmbedder:
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initializes local embedding model
        Recommended models:
        - paraphrase-multilingual-MiniLM-L12-v2: Multilingual, 384 dims
        - all-MiniLM-L6-v2: English, fast, 384 dims
        - all-mpnet-base-v2: English, best quality, 768 dims
        """
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded: {model_name} ({self.dimension} dimensions)")
    
    def encode(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generates embeddings for list of texts
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            batch_size=32,
            convert_to_numpy=True
        )
        return embeddings
    
    def similarity(self, text1: str, text2: str) -> float:
        """
        Calculates similarity between two texts
        """
        embeddings = self.encode([text1, text2], show_progress=False)
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(similarity)

# Usage
embedder = LocalEmbedder()

texts = [
    "Azure is a cloud computing platform",
    "Microsoft Azure offers cloud services",
    "Python is a programming language"
]

embeddings = embedder.encode(texts)
print(f"Shape: {embeddings.shape}")  # (3, 384)

# Similarities
sim_12 = embedder.similarity(texts[0], texts[1])
sim_13 = embedder.similarity(texts[0], texts[2])

print(f"Similarity 1-2: {sim_12:.4f}")  # ~0.78
print(f"Similarity 1-3: {sim_13:.4f}")  # ~0.25
```

#### Model Comparison

```python
# Script to compare different models
def compare_embedding_models():
    models = [
        "paraphrase-multilingual-MiniLM-L12-v2",
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2"
    ]
    
    test_pairs = [
        ("The dog runs", "The canine is running"),
        ("Machine learning", "Artificial intelligence"),
        ("Apple is a fruit", "Apple is a company")
    ]
    
    for model_name in models:
        print(f"\n{'='*50}")
        print(f"Model: {model_name}")
        print(f"{'='*50}")
        
        embedder = LocalEmbedder(model_name)
        
        for text1, text2 in test_pairs:
            sim = embedder.similarity(text1, text2)
            print(f"{text1[:30]:30} <-> {text2[:30]:30} = {sim:.4f}")

# Run comparison
# compare_embedding_models()
```

---

### Practical Comparison: Embeddings

| Aspect | Azure OpenAI | sentence-transformers |
|--------|--------------|----------------------|
| **Quality** | Excellent (SOTA) | Good to very good |
| **Dimensions** | 1536 / 3072 | 384 / 768 / 1024 |
| **Speed** | 50-100 texts/s | 10-50 texts/s (CPU) |
| **Cost** | $0.13 per 1M tokens | Free |
| **Languages** | 100+ languages | Depends on model |
| **Privacy** | Data sent to Azure | Local processing |
| **Best for** | Production, maximum quality | Development, critical privacy |

---

### Best Practices: Embeddings

1. **Normalization**: Ensure embeddings are normalized for cosine similarity
2. **Batch processing**: Process multiple texts together (more efficient)
3. **Cache**: Save embeddings to avoid recalculating
4. **Consistent model**: Use the same model for indexing and searching
5. **Truncation**: Handle texts exceeding model limit (8191 tokens for OpenAI)

```python
def embed_with_cache(texts: List[str], cache_file: str = "embeddings_cache.npz"):
    """
    Generates embeddings with cache to avoid recalculation
    """
    import hashlib
    import pickle
    
    # Load cache if exists
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
    
    embeddings = []
    texts_to_embed = []
    indices_to_embed = []
    
    for i, text in enumerate(texts):
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash in cache:
            embeddings.append(cache[text_hash])
        else:
            texts_to_embed.append(text)
            indices_to_embed.append(i)
            embeddings.append(None)
    
    # Generate missing embeddings
    if texts_to_embed:
        new_embeddings = generate_embeddings_azure(texts_to_embed)
        for idx, embedding in zip(indices_to_embed, new_embeddings):
            embeddings[idx] = embedding
            text_hash = hashlib.md5(texts[idx].encode()).hexdigest()
            cache[text_hash] = embedding
        
        # Save cache
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f)
    
    return embeddings
```

---

## Stage 3: Vector Storage and Retrieval

### Fundamental Concepts

A **vector store** (vector database) stores embeddings and enables efficient similarity search. Key features:

- **Approximate search**: Algorithms like HNSW, IVF for speed
- **Metadata filtering**: Combines vector search with traditional filters
- **Indexing**: Specialized structures for billions of vectors

### How does the search work?

```
1. User asks: "How to configure Azure Functions?"
2. Query → Embedding: [0.23, -0.56, ...]
3. Vector Store searches: Top K most similar vectors
4. Returns: Documents with highest cosine similarity
```

---

### Azure Tool: Azure AI Search (Vector Search)

#### Key Features

- **Hybrid search**: Combines vector + full-text + semantic
- **Scalable indexes**: Millions of documents
- **Advanced filtering**: By metadata, dates, categories
- **Native integration**: With Azure OpenAI and Document Intelligence

#### Advantages

✅ Hybrid search (vector + text + semantic)  
✅ Enterprise scalability  
✅ Built-in security and roles  
✅ Customizable scoring  

#### Disadvantages

❌ More complex configuration  
❌ Monthly cost per tier  
❌ Moderate learning curve  

#### Code Example

```python
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    VectorSearchProfile,
    HnswAlgorithmConfiguration
)
from azure.core.credentials import AzureKeyCredential
import os

# Configuration
service_endpoint = os.environ["AZURE_SEARCH_ENDPOINT"]
key = os.environ["AZURE_SEARCH_KEY"]
index_name = "rag-documents"

credential = AzureKeyCredential(key)

def create_search_index(dimension: int = 1536):
    """
    Creates vector search index in Azure AI Search
    """
    index_client = SearchIndexClient(service_endpoint, credential)
    
    # Define index fields
    fields = [
        SearchField(
            name="id",
            type=SearchFieldDataType.String,
            key=True
        ),
        SearchField(
            name="content",
            type=SearchFieldDataType.String,
            searchable=True
        ),
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=dimension,
            vector_search_profile_name="myHnswProfile"
        ),
        SearchField(
            name="source",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True
        ),
        SearchField(
            name="page",
            type=SearchFieldDataType.Int32,
            filterable=True
        )
    ]
    
    # Configure vector search
    vector_search = VectorSearch(
        profiles=[
            VectorSearchProfile(
                name="myHnswProfile",
                algorithm_configuration_name="myHnsw"
            )
        ],
        algorithms=[
            HnswAlgorithmConfiguration(
                name="myHnsw",
                parameters={
                    "m": 4,
                    "efConstruction": 400,
                    "efSearch": 500,
                    "metric": "cosine"
                }
            )
        ]
    )
    
    # Create index
    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search
    )
    
    index_client.create_or_update_index(index)
    print(f"Index '{index_name}' created successfully")

def index_documents(documents: List[Dict]):
    """
    Indexes documents with embeddings in Azure AI Search
    """
    search_client = SearchClient(service_endpoint, index_name, credential)
    
    # Format documents
    docs_to_index = []
    for i, doc in enumerate(documents):
        docs_to_index.append({
            "id": str(i),
            "content": doc["content"],
            "embedding": doc["embedding"],
            "source": doc["metadata"].get("source", "unknown"),
            "page": doc["metadata"].get("page", 0)
        })
    
    # Index in batches
    result = search_client.upload_documents(documents=docs_to_index)
    print(f"Indexed {len(result)} documents")

def search_documents(query_embedding: List[float], top_k: int = 5, filter_source: str = None):
    """
    Searches documents by vector similarity
    """
    search_client = SearchClient(service_endpoint, index_name, credential)
    
    # Build filter if specified
    filter_expr = f"source eq '{filter_source}'" if filter_source else None
    
    # Perform vector search
    results = search_client.search(
        search_text=None,
        vector_queries=[{
            "kind": "vector",
            "vector": query_embedding,
            "fields": "embedding",
            "k": top_k
        }],
        filter=filter_expr,
        select=["content", "source", "page"]
    )
    
    # Process results
    documents = []
    for result in results:
        documents.append({
            "content": result["content"],
            "source": result["source"],
            "page": result["page"],
            "score": result["@search.score"]
        })
    
    return documents

# Complete usage
if __name__ == "__main__":
    # 1. Create index
    create_search_index(dimension=1536)
    
    # 2. Prepare documents with embeddings
    sample_docs = [
        {
            "content": "Azure Functions allows running code without managing servers",
            "embedding": generate_embeddings_azure(["Azure Functions allows running code without managing servers"])[0],
            "metadata": {"source": "azure_docs.pdf", "page": 1}
        },
        {
            "content": "Azure OpenAI provides access to GPT-4 and GPT-4o models",
            "embedding": generate_embeddings_azure(["Azure OpenAI provides access to GPT-4 and GPT-4o models"])[0],
            "metadata": {"source": "azure_docs.pdf", "page": 5}
        }
    ]
    
    # 3. Index documents
    index_documents(sample_docs)
    
    # 4. Search
    query = "How to run serverless code in Azure?"
    query_embedding = generate_embeddings_azure([query])[0]
    
    results = search_documents(query_embedding, top_k=3)
    for doc in results:
        print(f"Score: {doc['score']:.4f} | {doc['content'][:50]}...")
```

#### Hybrid Search (Vector + Text)

One of the most powerful features of Azure AI Search is **hybrid search**:

```python
def hybrid_search(query: str, query_embedding: List[float], top_k: int = 5):
    """
    Combines vector search with full-text search
    """
    search_client = SearchClient(service_endpoint, index_name, credential)
    
    results = search_client.search(
        search_text=query,  # Text search
        vector_queries=[{
            "kind": "vector",
            "vector": query_embedding,
            "fields": "embedding",
            "k": top_k
        }],
        select=["content", "source", "page"],
        top=top_k
    )
    
    return [
        {
            "content": r["content"],
            "source": r["source"],
            "score": r["@search.score"]
        }
        for r in results
    ]

# Hybrid search combines:
# - Semantic relevance (vectors)
# - Exact keyword matching (BM25)
# Result: Higher retrieval precision
```

---

### Alternative Tool: Pinecone

#### Key Features

- **Serverless**: No infrastructure management
- **Massive scalability**: Billions of vectors
- **Low latency**: Queries in milliseconds
- **Namespaces**: Logical vector organization

#### Advantages

✅ Extremely fast and scalable  
✅ Simple and well-documented API  
✅ Generous free tier for development  
✅ Efficient metadata filtering  

#### Disadvantages

❌ Paid service for production  
❌ External service dependency  
❌ No native full-text search  

#### Code Example

```python
from pinecone import Pinecone, ServerlessSpec
import os
from typing import List, Dict

# Configuration
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

def create_pinecone_index(index_name: str, dimension: int = 1536):
    """
    Creates an index in Pinecone
    """
    # Check if exists
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Index '{index_name}' created")
    else:
        print(f"Index '{index_name}' already exists")
    
    return pc.Index(index_name)

def upsert_documents_pinecone(index, documents: List[Dict]):
    """
    Inserts or updates documents in Pinecone
    """
    vectors = []
    for i, doc in enumerate(documents):
        vectors.append({
            "id": f"doc_{i}",
            "values": doc["embedding"],
            "metadata": {
                "content": doc["content"],
                "source": doc["metadata"].get("source", "unknown"),
                "page": doc["metadata"].get("page", 0)
            }
        })
    
    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i+batch_size]
        index.upsert(vectors=batch)
    
    print(f"Inserted {len(vectors)} documents")

def search_pinecone(index, query_embedding: List[float], top_k: int = 5, 
                    filter_source: str = None) -> List[Dict]:
    """
    Similarity search in Pinecone
    """
    # Build filter
    filter_dict = None
    if filter_source:
        filter_dict = {"source": {"$eq": filter_source}}
    
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        filter=filter_dict
    )
    
    documents = []
    for match in results["matches"]:
        documents.append({
            "content": match["metadata"]["content"],
            "source": match["metadata"]["source"],
            "page": match["metadata"]["page"],
            "score": match["score"]
        })
    
    return documents

# Complete usage
if __name__ == "__main__":
    # 1. Create index
    index = create_pinecone_index("rag-documents", dimension=1536)
    
    # 2. Prepare documents (assuming embeddings already generated)
    documents = [
        {
            "content": "RAG combines retrieval with text generation",
            "embedding": [0.1, 0.2, ...],  # 1536 dim vector
            "metadata": {"source": "manual.pdf", "page": 1}
        }
    ]
    
    # 3. Index
    upsert_documents_pinecone(index, documents)
    
    # 4. Search
    query_embedding = [0.15, 0.25, ...]  # Query embedding
    results = search_pinecone(index, query_embedding, top_k=5)
    
    for doc in results:
        print(f"Score: {doc['score']:.4f} | {doc['content'][:50]}...")
```

---

### Alternative Tool: ChromaDB

#### Key Features

- **Open-source**: Completely free
- **Local execution**: No external dependencies
- **Embedded or server**: Flexible architecture
- **Python-first**: Intuitive API

#### Advantages

✅ Completely free and open-source  
✅ Local execution (maximum privacy)  
✅ Easy to configure and use  
✅ Optional persistence  

#### Disadvantages

❌ Less scalable than cloud solutions  
❌ No advanced hybrid search  
❌ Limited performance with millions of documents  

#### Code Example

```python
import chromadb
from chromadb.config import Settings
from typing import List, Dict

class ChromaVectorStore:
    def __init__(self, collection_name: str = "rag_documents", persist_dir: str = "./chroma_db"):
        """
        Initializes ChromaDB with persistence
        """
        self.client = chromadb.PersistentClient(path=persist_dir)
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        print(f"Collection '{collection_name}' ready ({self.collection.count()} documents)")
    
    def add_documents(self, documents: List[Dict]):
        """
        Adds documents to the collection
        """
        ids = []
        embeddings = []
        contents = []
        metadatas = []
        
        for i, doc in enumerate(documents):
            ids.append(f"doc_{i}_{hash(doc['content']) % 10000}")
            embeddings.append(doc["embedding"])
            contents.append(doc["content"])
            metadatas.append({
                "source": doc["metadata"].get("source", "unknown"),
                "page": doc["metadata"].get("page", 0)
            })
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas
        )
        
        print(f"Added {len(documents)} documents")
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter_source: str = None) -> List[Dict]:
        """
        Similarity search
        """
        # Build filter
        where_filter = None
        if filter_source:
            where_filter = {"source": {"$eq": filter_source}}
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        documents = []
        for i in range(len(results["documents"][0])):
            # Chroma returns distance, convert to similarity
            similarity = 1 - results["distances"][0][i]
            
            documents.append({
                "content": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "page": results["metadatas"][0][i]["page"],
                "score": similarity
            })
        
        return documents
    
    def delete_collection(self):
        """
        Deletes the entire collection
        """
        self.client.delete_collection(self.collection.name)
        print("Collection deleted")

# Complete usage
if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    
    # Initialize embedder and vector store
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    vector_store = ChromaVectorStore("my_rag")
    
    # Sample documents
    texts = [
        "Python is a versatile programming language",
        "Machine learning uses algorithms to learn from data",
        "RAG improves LLM responses with external context"
    ]
    
    # Generate embeddings and add documents
    embeddings = embedder.encode(texts).tolist()
    
    documents = [
        {
            "content": text,
            "embedding": emb,
            "metadata": {"source": "tutorial.pdf", "page": i+1}
        }
        for i, (text, emb) in enumerate(zip(texts, embeddings))
    ]
    
    vector_store.add_documents(documents)
    
    # Search
    query = "What is artificial intelligence?"
    query_embedding = embedder.encode([query])[0].tolist()
    
    results = vector_store.search(query_embedding, top_k=2)
    
    for doc in results:
        print(f"Score: {doc['score']:.4f}")
        print(f"Content: {doc['content']}")
        print("---")
```

---

### Practical Comparison: Vector Stores

| Aspect | Azure AI Search | Pinecone | ChromaDB |
|--------|----------------|----------|----------|
| **Type** | Cloud managed | Cloud managed | Open-source |
| **Scalability** | Very high | Very high | Moderate |
| **Hybrid search** | ✅ Native | ❌ Vector only | ❌ Vector only |
| **Cost** | $$$$ | $$$ | Free |
| **Latency** | ~50ms | ~20ms | ~10ms (local) |
| **Max vectors** | Millions | Billions | Thousands/Millions |
| **Metadata filtering** | Very powerful | Powerful | Basic |
| **Setup** | Moderate | Easy | Very easy |
| **Best for** | Enterprise, hybrid | Production, scale | Development, POC |

---

### Best Practices: Vector Stores

1. **Choose the right index**: HNSW for quality, IVF for speed
2. **Optimize top_k**: More results isn't always better (noise)
3. **Use filters**: Reduce search space with metadata
4. **Monitor latency**: Set SLAs and alerts
5. **Regular backup**: Indexes are expensive to rebuild

```python
class VectorStoreManager:
    """
    Wrapper class to abstract the specific vector store
    """
    def __init__(self, store_type: str = "chroma", **kwargs):
        self.store_type = store_type
        
        if store_type == "chroma":
            self.store = ChromaVectorStore(**kwargs)
        elif store_type == "pinecone":
            self.index = create_pinecone_index(**kwargs)
        elif store_type == "azure":
            create_search_index(**kwargs)
            self.store = None  # Uses global functions
        else:
            raise ValueError(f"Store type '{store_type}' not supported")
    
    def add(self, documents: List[Dict]):
        if self.store_type == "chroma":
            self.store.add_documents(documents)
        elif self.store_type == "pinecone":
            upsert_documents_pinecone(self.index, documents)
        elif self.store_type == "azure":
            index_documents(documents)
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        if self.store_type == "chroma":
            return self.store.search(query_embedding, top_k)
        elif self.store_type == "pinecone":
            return search_pinecone(self.index, query_embedding, top_k)
        elif self.store_type == "azure":
            return search_documents(query_embedding, top_k)

# Usage - easy to switch between backends
store = VectorStoreManager("chroma", collection_name="test")
# store = VectorStoreManager("pinecone", index_name="test", dimension=1536)
# store = VectorStoreManager("azure", dimension=1536)
```

---

## Stage 4: Response Generation

### Fundamental Concepts

**Generation** is where the LLM produces responses based on the retrieved context. This stage is the "heart" of RAG:

- **Prompt engineering**: How to structure context for the model
- **Grounding**: Anchoring responses in real documents
- **Hallucination control**: Techniques for context-faithful responses
- **Streaming**: Real-time responses for better UX

### Anatomy of a RAG Prompt

```
┌─────────────────────────────────────────────────────────┐
│ SYSTEM PROMPT                                           │
│ "You are an assistant that responds based only on      │
│  the provided context..."                               │
├─────────────────────────────────────────────────────────┤
│ RETRIEVED CONTEXT                                       │
│ [Document 1]: "Azure Functions is a service..."         │
│ [Document 2]: "To configure triggers..."                │
│ [Document 3]: "Bindings allow..."                       │
├─────────────────────────────────────────────────────────┤
│ USER QUESTION                                           │
│ "How do I configure an HTTP trigger in Azure Functions?"│
├─────────────────────────────────────────────────────────┤
│ ADDITIONAL INSTRUCTIONS                                 │
│ "If you cannot find the answer in the context,         │
│  indicate that you don't have enough information."      │
└─────────────────────────────────────────────────────────┘
```

---

### Azure Tool: Azure OpenAI (GPT-4 / GPT-4o)

#### Key Features

- **GPT-4o**: Latest model, multimodal, fast
- **GPT-4 Turbo**: 128K context, excellent reasoning
- **GPT-4**: Base model, very reliable
- **Enterprise security**: Data not used for training

#### Advantages

✅ State-of-the-art models  
✅ Data remains in your Azure tenant  
✅ Regulatory compliance (GDPR, HIPAA)  
✅ Integration with other Azure services  
✅ Configurable content filtering  

#### Disadvantages

❌ Cost per token (input and output)  
❌ Requires approval for some models  
❌ Rate limits depending on tier  

#### Code Example

```python
from openai import AzureOpenAI
import os
from typing import List, Dict, Generator

# Configuration
client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2024-02-15-preview",
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"]
)

# Deployment names (configured in Azure Portal)
GPT4_DEPLOYMENT = "gpt-4o"  # or "gpt-4", "gpt-4-turbo"

def create_rag_prompt(question: str, context_docs: List[Dict], 
                      system_prompt: str = None) -> List[Dict]:
    """
    Builds the prompt for RAG with retrieved context
    """
    if system_prompt is None:
        system_prompt = """You are an expert assistant that answers questions based 
ONLY on the provided context. 

Important rules:
1. Answer only with information from the context
2. If you cannot find the answer, say "I don't have enough information to answer"
3. Cite sources when possible (e.g.: "According to document X...")
4. Be concise but complete
5. Use Markdown format when appropriate"""

    # Format context
    context_text = "\n\n".join([
        f"[Document {i+1} - {doc.get('source', 'Unknown source')}, "
        f"Page {doc.get('page', 'N/A')}]:\n{doc['content']}"
        for i, doc in enumerate(context_docs)
    ])
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"""Context:
{context_text}

---

Question: {question}

Answer based only on the context above."""}
    ]
    
    return messages

def generate_response_azure(question: str, context_docs: List[Dict], 
                            temperature: float = 0.3,
                            max_tokens: int = 1000) -> str:
    """
    Generates response using Azure OpenAI
    """
    messages = create_rag_prompt(question, context_docs)
    
    response = client.chat.completions.create(
        model=GPT4_DEPLOYMENT,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    return response.choices[0].message.content

def generate_response_streaming(question: str, context_docs: List[Dict],
                                 temperature: float = 0.3) -> Generator[str, None, None]:
    """
    Generates response with streaming for better UX
    """
    messages = create_rag_prompt(question, context_docs)
    
    response = client.chat.completions.create(
        model=GPT4_DEPLOYMENT,
        messages=messages,
        temperature=temperature,
        stream=True
    )
    
    for chunk in response:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content

def generate_with_citations(question: str, context_docs: List[Dict]) -> Dict:
    """
    Generates structured response with explicit citations
    """
    system_prompt = """You are an assistant that responds with explicit citations.
    
REQUIRED response format (JSON):
{
    "answer": "Your answer here",
    "citations": [
        {"doc_index": 1, "quote": "quoted text from document"},
        {"doc_index": 2, "quote": "another quoted text"}
    ],
    "confidence": "high/medium/low"
}

Only respond with JSON, no additional text."""
    
    messages = create_rag_prompt(question, context_docs, system_prompt)
    
    response = client.chat.completions.create(
        model=GPT4_DEPLOYMENT,
        messages=messages,
        temperature=0.1,
        response_format={"type": "json_object"}
    )
    
    import json
    return json.loads(response.choices[0].message.content)

# Complete usage
if __name__ == "__main__":
    # Simulate retrieved documents
    context_docs = [
        {
            "content": "Azure Functions is a serverless compute service that allows running code without managing infrastructure. It supports multiple languages like Python, C#, JavaScript and Java.",
            "source": "azure_functions_overview.pdf",
            "page": 1,
            "score": 0.92
        },
        {
            "content": "To create an HTTP trigger, define a function with the @app.route() decorator in Python or the httpTrigger binding in function.json. The trigger activates when an HTTP request is received.",
            "source": "azure_functions_triggers.pdf", 
            "page": 15,
            "score": 0.88
        }
    ]
    
    question = "How can I create a function that responds to HTTP requests?"
    
    # Simple response
    response = generate_response_azure(question, context_docs)
    print("=== Simple Response ===")
    print(response)
    
    # Streaming response
    print("\n=== Streaming Response ===")
    for chunk in generate_response_streaming(question, context_docs):
        print(chunk, end="", flush=True)
    print()
    
    # Response with citations
    print("\n=== Response with Citations ===")
    cited_response = generate_with_citations(question, context_docs)
    print(f"Answer: {cited_response['answer']}")
    print(f"Citations: {cited_response['citations']}")
    print(f"Confidence: {cited_response['confidence']}")
```

---

### Alternative Tool: Direct OpenAI API

#### Key Features

- **Direct access**: No Azure intermediaries
- **Latest models**: Sometimes available earlier
- **Simple API**: Same `openai` library
- **Competitive pricing**: Especially GPT-4o mini

#### Advantages

✅ Simpler setup  
✅ No Azure account needed  
✅ Models available immediately  
✅ Free tier for testing  

#### Disadvantages

❌ Data processed on OpenAI servers  
❌ Less control over data residency  
❌ No native Azure services integration  

#### Code Example

```python
from openai import OpenAI
import os
from typing import List, Dict

# Configuration - Direct OpenAI API
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

def generate_response_openai(question: str, context_docs: List[Dict],
                              model: str = "gpt-4o",
                              temperature: float = 0.3) -> str:
    """
    Generates response using direct OpenAI API
    """
    # Format context
    context_text = "\n\n".join([
        f"[{doc.get('source', 'Doc')}]: {doc['content']}"
        for doc in context_docs
    ])
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Answer based only on the context. If you don't have information, indicate it."
            },
            {
                "role": "user", 
                "content": f"Context:\n{context_text}\n\nQuestion: {question}"
            }
        ],
        temperature=temperature
    )
    
    return response.choices[0].message.content

# Available models and their characteristics
OPENAI_MODELS = {
    "gpt-4o": {"context": 128000, "cost_input": 5.0, "cost_output": 15.0},
    "gpt-4o-mini": {"context": 128000, "cost_input": 0.15, "cost_output": 0.60},
    "gpt-4-turbo": {"context": 128000, "cost_input": 10.0, "cost_output": 30.0},
    "gpt-3.5-turbo": {"context": 16385, "cost_input": 0.50, "cost_output": 1.50}
}
# Costs per 1M tokens (USD)
```

---

### Alternative Tool: Ollama (Local Models)

#### Key Features

- **100% local execution**: No internet connection needed
- **Open models**: Llama 3, Mistral, Phi-3, Gemma
- **Total privacy**: Data never leaves your machine
- **GPU or CPU**: Flexible depending on hardware

#### Advantages

✅ Completely free  
✅ Maximum privacy  
✅ No rate limits  
✅ Works offline  

#### Disadvantages

❌ Requires powerful hardware (GPU recommended)  
❌ Quality inferior to GPT-4  
❌ More complex setup  

#### Code Example

```python
import requests
from typing import List, Dict, Generator
import json

class OllamaClient:
    """
    Client for local Ollama API
    """
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.models = self._list_models()
        print(f"Ollama connected. Available models: {self.models}")
    
    def _list_models(self) -> List[str]:
        """Lists installed models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            return [m["name"] for m in response.json().get("models", [])]
        except:
            return []
    
    def generate(self, prompt: str, model: str = "llama3.1:8b",
                 temperature: float = 0.3, max_tokens: int = 1000) -> str:
        """
        Generates response with local model
        """
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
        )
        
        return response.json()["response"]
    
    def generate_stream(self, prompt: str, model: str = "llama3.1:8b",
                        temperature: float = 0.3) -> Generator[str, None, None]:
        """
        Generates response with streaming
        """
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": temperature}
            },
            stream=True
        )
        
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if "response" in data:
                    yield data["response"]
    
    def chat(self, messages: List[Dict], model: str = "llama3.1:8b",
             temperature: float = 0.3) -> str:
        """
        Chat with message history
        """
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature}
            }
        )
        
        return response.json()["message"]["content"]

def generate_response_ollama(question: str, context_docs: List[Dict],
                              model: str = "llama3.1:8b") -> str:
    """
    RAG with Ollama - local models
    """
    client = OllamaClient()
    
    # Format context
    context_text = "\n\n".join([
        f"[{doc.get('source', 'Document')}]: {doc['content']}"
        for doc in context_docs
    ])
    
    prompt = f"""You are an expert assistant. Answer the question based ONLY on the provided context.

Context:
{context_text}

Question: {question}

Instructions:
- Answer only with information from the context
- If you cannot find the answer, indicate that you don't have enough information
- Be concise but complete

Answer:"""
    
    return client.generate(prompt, model=model)

# Recommended models for Ollama
OLLAMA_MODELS = {
    "llama3.1:8b": {"params": "8B", "ram": "8GB", "quality": "Good"},
    "llama3.1:70b": {"params": "70B", "ram": "48GB", "quality": "Excellent"},
    "mistral:7b": {"params": "7B", "ram": "6GB", "quality": "Good"},
    "mixtral:8x7b": {"params": "47B", "ram": "32GB", "quality": "Very good"},
    "phi3:mini": {"params": "3.8B", "ram": "4GB", "quality": "Acceptable"},
    "gemma2:9b": {"params": "9B", "ram": "8GB", "quality": "Good"},
    "qwen2:7b": {"params": "7B", "ram": "6GB", "quality": "Good"}
}

# Usage
if __name__ == "__main__":
    context_docs = [
        {"content": "Python was created by Guido van Rossum in 1991.", "source": "wiki.pdf"},
        {"content": "Python is known for its clear and readable syntax.", "source": "tutorial.pdf"}
    ]
    
    response = generate_response_ollama(
        "Who created Python and when?",
        context_docs,
        model="llama3.1:8b"
    )
    print(response)
```

#### Ollama Installation

```bash
# Windows (PowerShell)
winget install Ollama.Ollama

# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Download model
ollama pull llama3.1:8b
ollama pull mistral:7b

# Verify installation
ollama list
```

---

### Practical Comparison: Generation

| Aspect | Azure OpenAI | OpenAI API | Ollama |
|--------|--------------|------------|--------|
| **Quality** | Excellent | Excellent | Good to very good |
| **Privacy** | High (data in your tenant) | Medium | Maximum (local) |
| **Cost** | $$$ | $$$ | Free |
| **Latency** | ~1-3s | ~1-2s | ~2-10s (depends on HW) |
| **Max context** | 128K tokens | 128K tokens | 8K-128K depending on model |
| **Offline** | ❌ | ❌ | ✅ |
| **Setup** | Moderate | Easy | Moderate |
| **Best for** | Enterprise, compliance | Startups, development | Privacy, POC |

---

### Best Practices: Generation

1. **Low temperature** (0.1-0.3): For more factual and consistent responses
2. **Limit output tokens**: Avoid excessively long responses
3. **Prompt engineering**: Clear and specific instructions
4. **Context management**: Don't overload the prompt, select relevant documents
5. **Fallback strategy**: Have a plan B if the model doesn't respond

```python
class RAGGenerator:
    """
    RAG Generator with fallback between providers
    """
    def __init__(self, primary: str = "azure", fallback: str = "ollama"):
        self.primary = primary
        self.fallback = fallback
    
    def generate(self, question: str, context_docs: List[Dict]) -> Dict:
        """
        Generates response with automatic fallback
        """
        try:
            if self.primary == "azure":
                response = generate_response_azure(question, context_docs)
                provider = "azure"
            elif self.primary == "openai":
                response = generate_response_openai(question, context_docs)
                provider = "openai"
            else:
                response = generate_response_ollama(question, context_docs)
                provider = "ollama"
                
        except Exception as e:
            print(f"Error with {self.primary}: {e}. Using fallback...")
            
            if self.fallback == "ollama":
                response = generate_response_ollama(question, context_docs)
                provider = "ollama"
            else:
                raise e
        
        return {
            "response": response,
            "provider": provider,
            "question": question,
            "num_context_docs": len(context_docs)
        }

# Usage
generator = RAGGenerator(primary="azure", fallback="ollama")
result = generator.generate("What is RAG?", context_docs)
print(f"Response from {result['provider']}: {result['response']}")
```

---

## Stage 5: Evaluation

### Fundamental Concepts

**Evaluation** is crucial for measuring and improving the quality of a RAG system. Without objective metrics, it's impossible to know if changes improve or worsen the system.

#### Why evaluate?

- **Detect regressions**: Ensure changes don't worsen quality
- **Compare configurations**: Different embeddings, chunking strategies, prompts
- **Establish baselines**: Measure current state before optimizing
- **Justify decisions**: Objective data for stakeholders

#### RAG Evaluation Dimensions

```
┌─────────────────────────────────────────────────────────────┐
│                    RAG EVALUATION                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │ RETRIEVAL   │    │ GENERATION  │    │ END-TO-END  │     │
│  │             │    │             │    │             │     │
│  │ • Precision │    │ • Faithful- │    │ • Answer    │     │
│  │ • Recall    │    │   ness      │    │   Correct-  │     │
│  │ • MRR       │    │ • Relevance │    │   ness      │     │
│  │ • NDCG      │    │ • Coherence │    │ • Latency   │     │
│  │             │    │             │    │ • Cost      │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Key Metrics Explained

| Metric | What it measures | Range | Interpretation |
|--------|-----------------|-------|----------------|
| **Context Precision** | % of retrieved documents that are relevant | 0-1 | >0.8 excellent |
| **Context Recall** | % of necessary information that was retrieved | 0-1 | >0.7 good |
| **Faithfulness** | Is the answer based on the context? | 0-1 | >0.9 critical |
| **Answer Relevancy** | Does the answer address the question? | 0-1 | >0.8 good |
| **Answer Correctness** | Is the answer factually correct? | 0-1 | >0.85 target |

---

### Azure Tool: Prompt Flow + Azure ML

#### Key Features

- **Prompt Flow**: Visual design of evaluation pipelines
- **Azure ML**: Experiment tracking, run comparison
- **Built-in evaluators**: Groundedness, Relevance, Coherence, Fluency
- **CI/CD integration**: Automated evaluation in pipelines

#### Advantages

✅ Intuitive visual interface  
✅ Native experiment tracking  
✅ Pre-configured evaluators  
✅ Automatic scaling  
✅ Azure DevOps integration  

#### Disadvantages

❌ Initial learning curve  
❌ Cost per compute  
❌ Requires Azure ML account  

#### Code Example

```python
from promptflow.core import Prompty
from promptflow.evals.evaluators import (
    GroundednessEvaluator,
    RelevanceEvaluator,
    CoherenceEvaluator,
    FluencyEvaluator,
    SimilarityEvaluator
)
from promptflow.evals.evaluate import evaluate
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
import pandas as pd
import os

# Azure ML Configuration
ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
    resource_group_name=os.environ["AZURE_RESOURCE_GROUP"],
    workspace_name=os.environ["AZURE_ML_WORKSPACE"]
)

# Model configuration for evaluators
model_config = {
    "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
    "api_key": os.environ["AZURE_OPENAI_KEY"],
    "azure_deployment": "gpt-4o",
    "api_version": "2024-02-15-preview"
}

def setup_evaluators():
    """
    Configures Prompt Flow evaluators
    """
    evaluators = {
        "groundedness": GroundednessEvaluator(model_config),
        "relevance": RelevanceEvaluator(model_config),
        "coherence": CoherenceEvaluator(model_config),
        "fluency": FluencyEvaluator(model_config)
    }
    return evaluators

def evaluate_single_response(question: str, answer: str, context: str,
                              ground_truth: str = None) -> dict:
    """
    Evaluates a single response
    """
    evaluators = setup_evaluators()
    
    results = {}
    
    # Groundedness: Is the answer grounded in the context?
    results["groundedness"] = evaluators["groundedness"](
        answer=answer,
        context=context
    )
    
    # Relevance: Is the answer relevant to the question?
    results["relevance"] = evaluators["relevance"](
        question=question,
        answer=answer,
        context=context
    )
    
    # Coherence: Is the answer coherent?
    results["coherence"] = evaluators["coherence"](
        answer=answer
    )
    
    # Fluency: Does the answer have good fluency?
    results["fluency"] = evaluators["fluency"](
        answer=answer
    )
    
    return results

def evaluate_rag_dataset(test_data: pd.DataFrame, rag_pipeline_func) -> dict:
    """
    Evaluates a complete dataset of questions/answers
    
    test_data must have columns: question, ground_truth (optional)
    """
    evaluators = setup_evaluators()
    
    # Run RAG for each question
    results = []
    for idx, row in test_data.iterrows():
        # Get RAG response
        rag_result = rag_pipeline_func(row["question"])
        
        result = {
            "question": row["question"],
            "answer": rag_result["answer"],
            "context": rag_result["context"],
            "ground_truth": row.get("ground_truth", "")
        }
        results.append(result)
    
    # Convert to DataFrame for evaluation
    eval_df = pd.DataFrame(results)
    
    # Run evaluation with Prompt Flow
    eval_results = evaluate(
        data=eval_df,
        evaluators=evaluators,
        evaluator_config={
            "groundedness": {
                "answer": "${data.answer}",
                "context": "${data.context}"
            },
            "relevance": {
                "question": "${data.question}",
                "answer": "${data.answer}",
                "context": "${data.context}"
            }
        },
        azure_ai_project={
            "subscription_id": os.environ["AZURE_SUBSCRIPTION_ID"],
            "resource_group_name": os.environ["AZURE_RESOURCE_GROUP"],
            "project_name": os.environ["AZURE_ML_WORKSPACE"]
        }
    )
    
    return eval_results

def create_evaluation_report(eval_results: dict) -> str:
    """
    Generates formatted evaluation report
    """
    report = """
╔══════════════════════════════════════════════════════════╗
║              RAG EVALUATION REPORT                       ║
╠══════════════════════════════════════════════════════════╣
"""
    
    metrics = eval_results.get("metrics", {})
    
    for metric_name, score in metrics.items():
        status = "✅" if score >= 0.8 else "⚠️" if score >= 0.6 else "❌"
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        report += f"║ {metric_name:20} {bar} {score:.2f} {status} ║\n"
    
    report += """╠══════════════════════════════════════════════════════════╣
║ Interpretation:                                          ║
║ ✅ >= 0.8: Excellent  ⚠️ >= 0.6: Acceptable  ❌ < 0.6: Improve ║
╚══════════════════════════════════════════════════════════╝
"""
    return report

# Usage
if __name__ == "__main__":
    # Individual evaluation
    result = evaluate_single_response(
        question="What is Azure Functions?",
        answer="Azure Functions is a serverless service that allows running code without managing infrastructure.",
        context="Azure Functions is a serverless compute service from Microsoft Azure that allows developers to run code on demand without provisioning or managing servers."
    )
    
    print("=== Individual Evaluation ===")
    for metric, score in result.items():
        print(f"{metric}: {score}")
```

#### Evaluation with Azure ML Studio

```python
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Data
from azure.identity import DefaultAzureCredential
import mlflow

def track_evaluation_experiment(experiment_name: str, eval_results: dict,
                                  config: dict):
    """
    Records evaluation in Azure ML for tracking
    """
    mlflow.set_tracking_uri(ml_client.workspaces.get().mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run():
        # Log configuration
        mlflow.log_params(config)
        
        # Log metrics
        for metric_name, score in eval_results.get("metrics", {}).items():
            mlflow.log_metric(metric_name, score)
        
        # Log artifacts (dataset, detailed results)
        mlflow.log_dict(eval_results, "evaluation_results.json")
        
        print(f"Evaluation recorded in experiment: {experiment_name}")

# Compare different configurations
configs_to_test = [
    {"chunk_size": 500, "embedding_model": "text-embedding-3-small", "top_k": 3},
    {"chunk_size": 1000, "embedding_model": "text-embedding-3-small", "top_k": 5},
    {"chunk_size": 500, "embedding_model": "text-embedding-3-large", "top_k": 3},
]

# for config in configs_to_test:
#     results = run_rag_with_config(config, test_data)
#     track_evaluation_experiment("rag_optimization", results, config)
```

---

### Alternative Tool: Ragas

#### Key Features

- **Open-source**: Free and actively maintained
- **RAG-specific metrics**: Designed specifically to evaluate RAG
- **No cloud dependency**: Can use local models
- **LangChain integration**: Works well with the ecosystem

#### Advantages

✅ Completely free  
✅ Specialized RAG metrics  
✅ Easy to integrate  
✅ Excellent documentation  

#### Disadvantages

❌ Requires LLM for some metrics  
❌ Less enterprise integration  
❌ Manual experiment tracking  

#### Code Example

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
    answer_similarity
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
import pandas as pd
from typing import List, Dict

# Configure LLM and embeddings for Ragas
def setup_ragas_models():
    """
    Configures models for Ragas evaluation
    """
    # Using OpenAI (also works with Azure OpenAI)
    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
    
    return llm, embeddings

def prepare_ragas_dataset(data: List[Dict]) -> Dataset:
    """
    Prepares dataset in Ragas format
    
    Each element must have:
    - question: user question
    - answer: RAG generated answer
    - contexts: list of retrieved contexts
    - ground_truth: correct answer (optional, for some metrics)
    """
    return Dataset.from_dict({
        "question": [d["question"] for d in data],
        "answer": [d["answer"] for d in data],
        "contexts": [d["contexts"] for d in data],
        "ground_truth": [d.get("ground_truth", "") for d in data]
    })

def evaluate_with_ragas(test_data: List[Dict], 
                        metrics: List = None) -> Dict:
    """
    Evaluates RAG system with Ragas
    """
    llm, embeddings = setup_ragas_models()
    
    # Default metrics
    if metrics is None:
        metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    
    # Prepare dataset
    dataset = prepare_ragas_dataset(test_data)
    
    # Run evaluation
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings
    )
    
    return results

def evaluate_retrieval_only(questions: List[str], 
                            retrieved_contexts: List[List[str]],
                            ground_truth_contexts: List[List[str]]) -> Dict:
    """
    Evaluates only the retrieval component
    """
    data = [
        {
            "question": q,
            "answer": "",  # Not needed for retrieval metrics
            "contexts": ctx,
            "ground_truth": gt
        }
        for q, ctx, gt in zip(questions, retrieved_contexts, ground_truth_contexts)
    ]
    
    return evaluate_with_ragas(data, metrics=[context_precision, context_recall])

def evaluate_generation_only(questions: List[str],
                              answers: List[str],
                              contexts: List[List[str]]) -> Dict:
    """
    Evaluates only the generation component
    """
    data = [
        {
            "question": q,
            "answer": a,
            "contexts": ctx,
            "ground_truth": ""
        }
        for q, a, ctx in zip(questions, answers, contexts)
    ]
    
    return evaluate_with_ragas(data, metrics=[faithfulness, answer_relevancy])

class RagasEvaluator:
    """
    Complete evaluator with Ragas
    """
    def __init__(self):
        self.llm, self.embeddings = setup_ragas_models()
        self.history = []
    
    def evaluate(self, test_data: List[Dict], 
                 include_correctness: bool = False) -> Dict:
        """
        Complete evaluation
        """
        metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
        
        if include_correctness:
            metrics.append(answer_correctness)
        
        dataset = prepare_ragas_dataset(test_data)
        
        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=self.llm,
            embeddings=self.embeddings
        )
        
        # Save to history
        self.history.append({
            "timestamp": pd.Timestamp.now(),
            "num_samples": len(test_data),
            "results": dict(results)
        })
        
        return results
    
    def compare_runs(self) -> pd.DataFrame:
        """
        Compares multiple evaluation runs
        """
        if len(self.history) < 2:
            print("At least 2 evaluations needed to compare")
            return None
        
        comparison = []
        for i, run in enumerate(self.history):
            row = {"run": i + 1, "timestamp": run["timestamp"]}
            row.update(run["results"])
            comparison.append(row)
        
        return pd.DataFrame(comparison)
    
    def generate_report(self, results: Dict) -> str:
        """
        Generates visual report of results
        """
        report = "\n" + "="*60 + "\n"
        report += "           RAGAS EVALUATION REPORT\n"
        report += "="*60 + "\n\n"
        
        for metric, score in results.items():
            if isinstance(score, (int, float)):
                bar_length = int(score * 30)
                bar = "▓" * bar_length + "░" * (30 - bar_length)
                
                if score >= 0.8:
                    status = "✅ EXCELLENT"
                elif score >= 0.6:
                    status = "⚠️  ACCEPTABLE"
                else:
                    status = "❌ NEEDS WORK"
                
                report += f"{metric:25} [{bar}] {score:.3f} {status}\n"
        
        report += "\n" + "="*60 + "\n"
        report += "Metric Interpretations:\n"
        report += "• Faithfulness: Is the answer grounded in context?\n"
        report += "• Answer Relevancy: Does it answer the question?\n"
        report += "• Context Precision: Are retrieved docs relevant?\n"
        report += "• Context Recall: Is necessary info retrieved?\n"
        report += "="*60 + "\n"
        
        return report

# Complete usage
if __name__ == "__main__":
    # Test data (simulated - in production would come from RAG)
    test_data = [
        {
            "question": "What is Azure Functions?",
            "answer": "Azure Functions is a serverless service from Microsoft that allows running code without managing servers.",
            "contexts": [
                "Azure Functions is a serverless compute service that allows running code on demand.",
                "With Azure Functions, you can run code in response to events without provisioning infrastructure."
            ],
            "ground_truth": "Azure Functions is a serverless compute service from Microsoft Azure."
        },
        {
            "question": "How are embeddings created in Azure?",
            "answer": "To create embeddings in Azure, use the Azure OpenAI service with models like text-embedding-3-small.",
            "contexts": [
                "Azure OpenAI provides embedding models like text-embedding-3-small and text-embedding-3-large.",
                "Embeddings are generated by calling the Azure OpenAI embeddings endpoint."
            ],
            "ground_truth": "Embeddings in Azure are created using Azure OpenAI Embeddings."
        }
    ]
    
    # Create evaluator
    evaluator = RagasEvaluator()
    
    # Evaluate
    results = evaluator.evaluate(test_data)
    
    # Show report
    print(evaluator.generate_report(results))
    
    # Detailed results
    print("\nResults per sample:")
    print(results.to_pandas())
```

#### Detailed Ragas Metrics

```python
# Detailed explanation of each metric

"""
FAITHFULNESS
============
Measures if the answer is grounded in the retrieved context.
- Score 1.0: All information in the answer comes from the context
- Score 0.0: The answer contains information not present in the context

Calculation: Divides the answer into claims and verifies how many are
supported by the context.

Importance: CRITICAL - Low faithfulness indicates hallucinations.


ANSWER RELEVANCY
================
Measures if the answer is relevant to the original question.
- Score 1.0: The answer completely addresses the question
- Score 0.0: The answer has no relation to the question

Calculation: Generates questions from the answer and measures similarity
with the original question.

Importance: HIGH - Irrelevant answers frustrate users.


CONTEXT PRECISION
=================
Measures the proportion of retrieved documents that are relevant.
- Score 1.0: All retrieved documents are relevant
- Score 0.0: No retrieved document is relevant

Importance: MEDIUM - Irrelevant context can confuse the LLM.


CONTEXT RECALL
==============
Measures if all necessary information to answer was retrieved.
- Score 1.0: All necessary information was retrieved
- Score 0.0: No relevant information was retrieved

Calculation: Compares ground truth with retrieved contexts.

Importance: HIGH - Without sufficient information, no good answer.


ANSWER CORRECTNESS
==================
Measures the factual accuracy of the answer compared to ground truth.
- Score 1.0: The answer is factually identical to ground truth
- Score 0.0: The answer is incorrect

Requirement: Needs ground truth for each question.

Importance: CRITICAL for domains where precision is vital.
"""

# Function to interpret results
def interpret_ragas_results(results: Dict) -> Dict[str, str]:
    """
    Provides interpretation and recommendations based on scores
    """
    interpretations = {}
    
    if "faithfulness" in results:
        score = results["faithfulness"]
        if score < 0.7:
            interpretations["faithfulness"] = (
                f"⚠️ Low score ({score:.2f}). The model is hallucinating. "
                "Recommendations: 1) Improve prompt to emphasize context use, "
                "2) Reduce temperature, 3) Add explicit instruction not to invent."
            )
        else:
            interpretations["faithfulness"] = f"✅ Good ({score:.2f}). Well-grounded answers."
    
    if "context_recall" in results:
        score = results["context_recall"]
        if score < 0.6:
            interpretations["context_recall"] = (
                f"⚠️ Low score ({score:.2f}). Not retrieving enough information. "
                "Recommendations: 1) Increase top_k, 2) Improve chunking strategy, "
                "3) Review embedding quality."
            )
        else:
            interpretations["context_recall"] = f"✅ Good ({score:.2f}). Effective retrieval."
    
    if "context_precision" in results:
        score = results["context_precision"]
        if score < 0.6:
            interpretations["context_precision"] = (
                f"⚠️ Low score ({score:.2f}). Retrieving irrelevant documents. "
                "Recommendations: 1) Reduce top_k, 2) Improve embeddings, "
                "3) Implement reranking."
            )
        else:
            interpretations["context_precision"] = f"✅ Good ({score:.2f}). Relevant documents."
    
    if "answer_relevancy" in results:
        score = results["answer_relevancy"]
        if score < 0.7:
            interpretations["answer_relevancy"] = (
                f"⚠️ Low score ({score:.2f}). Answers don't address the question. "
                "Recommendations: 1) Improve prompt engineering, "
                "2) Ensure context is relevant to the question."
            )
        else:
            interpretations["answer_relevancy"] = f"✅ Good ({score:.2f}). Relevant answers."
    
    return interpretations
```

---

### Practical Comparison: Evaluation

| Aspect | Prompt Flow + Azure ML | Ragas |
|--------|----------------------|-------|
| **Cost** | Pay per compute | Free (+ LLM cost) |
| **Setup** | Moderate | Easy |
| **RAG metrics** | Generic | Specialized |
| **Tracking** | Native (MLflow) | Manual |
| **Visualization** | Azure ML Studio | Custom/Notebooks |
| **CI/CD** | Native integration | Requires config |
| **Local models** | Limited | Supported |
| **Best for** | Enterprise, tracking | Open-source, development |

---

### Best Practices: Evaluation

1. **Create a representative test set**: 50-100 questions covering diverse cases
2. **Include edge cases**: Unanswerable questions, ambiguous, multi-hop
3. **Evaluate regularly**: On each significant pipeline change
4. **Don't optimize just one metric**: Balance between all dimensions
5. **Human evaluation**: Automatic metrics don't capture everything

```python
def create_evaluation_test_set():
    """
    Template to create RAG evaluation test set
    """
    test_set = {
        # Direct questions (clear answer in documents)
        "direct_questions": [
            {
                "question": "What is X?",
                "ground_truth": "X is...",
                "difficulty": "easy"
            }
        ],
        
        # Synthesis questions (require combining information)
        "synthesis_questions": [
            {
                "question": "What are the differences between X and Y?",
                "ground_truth": "The main differences are...",
                "difficulty": "medium"
            }
        ],
        
        # Unanswerable questions (information not in documents)
        "unanswerable_questions": [
            {
                "question": "How much does product Z cost?",
                "ground_truth": "NO_ANSWER",  # We expect it to say it doesn't know
                "difficulty": "hard"
            }
        ],
        
        # Multi-hop questions (require reasoning)
        "multi_hop_questions": [
            {
                "question": "If I use X with Y, what limitations will I have?",
                "ground_truth": "The limitations are...",
                "difficulty": "hard"
            }
        ]
    }
    
    return test_set

# Convert to flat format for evaluation
def flatten_test_set(test_set: dict) -> List[Dict]:
    """
    Converts structured test set to flat list
    """
    flat = []
    for category, questions in test_set.items():
        for q in questions:
            q["category"] = category
            flat.append(q)
    return flat
```

---
