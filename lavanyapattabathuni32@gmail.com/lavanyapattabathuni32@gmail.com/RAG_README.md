# RAG-Based Question Answering System

## Overview
This project implements a **Retrieval-Augmented Generation (RAG)** system for question answering. It combines **vector-based retrieval** of relevant documents with a **large language model (LLM)** to generate concise answers. The system retrieves relevant context from a document corpus and generates answers strictly based on the retrieved information.

---

## Workflow

The workflow of this system can be divided into several key steps:

1. **Loading the Documents**
   - The system reads a set of documents stored in `docs.jsonl`. Each document has an `id` and a `text` field.
   - Example:
     ```json
     {"id": "doc1", "text": "This is a sample document text."}
     ```
   - All document texts are extracted and stored in a list for further processing.

2. **Loading Questions**
   - Questions are loaded from `questions.json`. Each question contains an `id` and `question` text.
   - Example:
     ```json
     {"id": "q1", "question": "What is RAG?"}
     ```
   - These questions will later be answered using the RAG pipeline.

3. **Encoding Documents**
   - The **SentenceTransformer** model `all-MiniLM-L6-v2` is used to generate embeddings for each document.
   - Embeddings are normalized for cosine similarity computation.
   - Document embeddings are stored in a **FAISS** index for efficient similarity search.

4. **Building the FAISS Index**
   - The FAISS library is used to store the document embeddings as a **vector index**.
   - This enables **fast retrieval** of the most relevant documents for a given query.

5. **Loading the LLM**
   - A causal language model, **TinyLlama-1.1B-Chat**, is loaded using Hugging Face Transformers.
   - The tokenizer is configured with `pad_token` if missing.
   - This model is used to generate answers from the retrieved context.

6. **Retrieving Context for a Question**
   - For each input question:
     - Encode the question using the embedding model.
     - Perform a **cosine similarity search** in the FAISS index.
     - Retrieve the top `k` most relevant documents (default `k=3`).
     - Combine the retrieved documents into a single **context string**.

7. **Prompting the LLM**
   - The retrieved context and the question are combined into a structured prompt:
     ```
     Context:
     <retrieved documents>

     Question: <question text>

     Answer concisely:
     ```
   - The prompt instructs the model to **answer only using the context** and to be **concise**.

8. **Generating the Answer**
   - The prompt is tokenized and passed to the LLM.
   - The model generates a short answer with constraints on:
     - Maximum tokens (`max_new_tokens=50`)
     - Sampling (`do_sample=False`) for deterministic output
     - Truncation to avoid exceeding token limits.
   - Post-processing extracts the final answer by removing the prompt text and extra characters.

9. **Storing the Results**
   - Each question-answer pair is stored in a list of dictionaries:
     ```json
     {
       "id": "q1",
       "question": "What is RAG?",
       "answer": "Retrieval-Augmented Generation"
     }
     ```
   - The results are saved to `rag_answers.json` in the `submission` folder.

---

## Key Components Used

1. **Python Libraries**
   - `json` → Loading and saving documents and questions
   - `numpy` → Handling embeddings as arrays
   - `faiss` → Fast similarity search for vector embeddings
   - `torch` → Working with PyTorch models
   - `transformers` → Loading LLMs and tokenizers
   - `sentence_transformers` → Generating embeddings for text

2. **Models**
   - **Embedding Model**: `all-MiniLM-L6-v2`  
     - Converts documents and questions into fixed-size vectors for similarity search.
   - **Language Model (LLM)**: `TinyLlama-1.1B-Chat`  
     - Generates concise answers based on the retrieved context.

3. **Data Storage**
   - Documents and questions are stored in **JSON/JSONL format**.
   - Document embeddings are stored in-memory in a **FAISS index**.
   - Generated answers are saved as a JSON file in the `submission` folder.

---

## System Flow (Summary)

1. Load documents (`docs.jsonl`) and extract text.
2. Load questions (`questions.json`) to be answered.
3. Encode documents into embeddings with **SentenceTransformer**.
4. Create a **FAISS index** for efficient vector search.
5. For each question:
   - Encode the question into a vector.
   - Retrieve top relevant documents from FAISS index.
   - Combine documents into a context string.
   - Construct a prompt for the LLM with context + question.
   - Generate a concise answer using the LLM.
   - Save the question and answer pair to results.
6. Store all results into `rag_answers.json`.

---

## Output Example

```json
[
  {
    "id": "q1",
    "question": "What is RAG?",
    "answer": "Retrieval-Augmented Generation"
  },
  {
    "id": "q2",
    "question": "Which model is used for embeddings?",
    "answer": "all-MiniLM-L6-v2"
  }
]
```

---

## Notes
- Answers are **strictly limited to information present in the retrieved documents**.
- Retrieval is **based on cosine similarity** of embeddings.
- The system can be extended by:
  - Using larger LLMs for more complex answers.
  - Storing embeddings in a persistent FAISS index for faster reloads.
  - Adjusting the number of retrieved documents (`k`) for broader context coverage.

