# AI Document Q&A

A small Retrieval-Augmented Generation (RAG) application. Upload a text-based PDF, ask a question, retrieve relevant passages using Gemini embeddings, and generate an answer grounded in those passages.

## Features

- PDF text extraction with page numbers
- Text chunking with overlap
- Semantic retrieval using Gemini embeddings and cosine similarity
- Question answering using the Gemini API
- Retrieved source passages shown with page numbers
- Streamlit user interface

## Tech stack

- Python
- Streamlit
- Google Gemini API (`google-genai`)
- Gemini Embeddings
- pypdf
- NumPy

## 1. Requirements

- Python 3.10 or newer
- A Gemini API key
- Internet connection for Gemini API calls

Create a Gemini API key from Google AI Studio: https://aistudio.google.com/app/apikey

## 2. Set up the project

Open a terminal in this project folder.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and replace the placeholder with your API key:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-3.8-flash
```

Do not share your API key or upload the `.env` file to GitHub.

## 3. Run the application

```powershell
streamlit run app.py
```

The app opens in your browser. Upload a text-based PDF and ask a question.

## 4. How the application works

1. `extract_pdf_pages()` extracts text from each PDF page.
2. `split_pages_into_chunks()` divides page text into overlapping chunks.
3. `embed_texts()` converts each chunk into a vector using Gemini Embeddings.
4. `retrieve_relevant_chunks()` embeds the question and ranks document chunks using cosine similarity.
5. `answer_question()` sends the retrieved passages and question to Gemini and instructs it not to answer beyond the supplied context.

This is a basic RAG pipeline: retrieval happens before answer generation.

## 5. Important limitations

- Scanned/image-only PDFs are not supported because OCR is not included.
- Each document chunk is embedded separately, so processing large PDFs can take time and incur API usage.
- Retrieval quality depends on the document text and the selected passages.
- The app keeps the processed document and chat history in the current Streamlit session; it does not provide permanent storage or user accounts.
- The answer is AI-generated. Verify important information against the cited source pages.

## Resume description (only after you have run and tested it)

**AI Document Q&A using RAG**
- Built a document question-answering application that extracts text from PDFs, splits it into overlapping chunks, and retrieves relevant passages using Gemini embeddings.
- Used cosine similarity to identify context relevant to user questions and Gemini to generate answers grounded in retrieved document passages.
- Developed an interactive Streamlit interface and displayed source passages with page numbers.

## Interview explanation

**What is RAG?** Retrieval-Augmented Generation first retrieves relevant information from an external source and then supplies that information to an LLM so it can generate a context-grounded answer.

**Why chunking?** Long documents are divided into smaller sections so relevant information can be retrieved without sending the entire document for every question.

**Why embeddings?** Embeddings represent text as numerical vectors. Similar meanings tend to have vectors that are closer in the embedding space.

**Why cosine similarity?** It measures the direction-based similarity between the question vector and document chunk vectors.

**Does this project use LangChain or LangGraph?** No. It uses the Google Gen AI SDK directly. Do not list LangChain or LangGraph as tools used in this project unless you separately implement them.
