# LangChain AI Agent Project

This is a simple LangChain-based AI agent for answering questions about fluid mechanics using a text document as the knowledge source.

## Project Overview

- `app.py` loads a local document from `data/fluidmechanics.txt`
- The document is split into smaller chunks using `RecursiveCharacterTextSplitter`
- A FAISS vector store is created using Hugging Face embeddings
- User questions are retrieved from similar document chunks and passed to a Hugging Face inference chat model

## Requirements

- Python 3.10+ (recommended)
- A Hugging Face API token stored in an environment variable

## Setup

1. Create and activate a Python virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root with your Hugging Face token:

```env
HF_Token=your_huggingface_token_here
```

## Usage

Run the application:

```bash
python app.py
```

Type a question about fluid mechanics and press Enter. Type `exit` or `quit` to stop the program.

## Project Structure

- `app.py` - main application logic
- `requirements.txt` - Python dependencies
- `data/fluidmechanics.txt` - source knowledge document

## Notes

- The model used for generation is `deepseek-ai/DeepSeek-V4-Pro`
- Document embeddings use `sentence-transformers/all-MiniLM-L6-v2`
- If the answer is not found in the retrieved context, the agent will respond with a fallback message
