import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
HF_TOKEN = os.getenv("HF_Token")

client = InferenceClient(token=HF_TOKEN)

GENERATION_MODEL = "deepseek-ai/DeepSeek-V4-Pro"


def load_document():
    loader = TextLoader("data/fluidmechanics.txt", encoding="utf-8")
    documents = loader.load()

    return documents

def split_document(documents):
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=80, 
        chunk_overlap=20)
    chunks = text_splitter.split_documents(documents)

    return chunks

def create_stores(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    vector_store = FAISS.from_documents(chunks, embeddings)

    return vector_store

def build_prompt(question, retrieved_docs):
    context = "\n\n".join(
        [
            f"source {i + 1}: \n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
            ]
            )
    prompt = f"""
    You are an expert in the field fluid mechanics. Useonly the context below toanswer the user's question.
    If the answer is not in the context, please say "I didn't find that in the provided context."
    
    context: {context}

    Question: {question}
    """

    return prompt

def generate_answer(question, retrieved_docs):
    prompt = build_prompt(question, retrieved_docs)

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {
            "role": "system", 
             "content": "You are an expert in the field fluid mechanics. Beconcise and friendly."
             },
            {
            "role": "user",
            "content": prompt
            }
            ],
      
        temperature=0.7
    )
    return response.choices[0].message.content

def main():
    print("Loading document...")
    documents = load_document()

    print("Splitting document into chunks...")
    chunks = split_document(documents)

    print("Creating vector store...")
    vector_store = create_stores(chunks)

    retriever= vector_store.as_retriever(search_kwargs={
        "k": 3
        }
        )
    
    print("\nMimoisready")
    print("Ask a question about fluid mechanics (type 'exit' to quit):")

    while True:
        question = input("\nQuestion: ")
        if question.lower() in ["exit", "quit"]:
            print("Exiting the program.")
            break

        retrieved_docs = retriever.invoke(question)
        print(f"\nRetrieved {len(retrieved_docs)} documents.")

        for i, doc in enumerate(retrieved_docs):
            print(f"\nDocument {i + 1}:\n{doc.metadata['source']}")
            print(f"Content:\n{doc.page_content}")

        answer = generate_answer(question, retrieved_docs)

        print(f"\nAnswer: {answer}")
        print("\n" + "-" * 50 + "\n")

        print("\nAsk another question or type 'exit' to quit.")

if __name__ == "__main__":
    main()
