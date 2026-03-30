import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai

load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

DB_FOLDER = "db"

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=DB_FOLDER,
    embedding_function=embedding
)

def ask_question(question):
    results = db.similarity_search(question, k=3)


    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    prompt = f"""
        You are a helpful assistant.

        Answer the question ONLY using the context below.
        If the answer is not in the context, say:
        "I could not find that in the uploaded documents."

        Context:
        {context}

        Question:
        {question}
        """

    model = genai.GenerativeModel("gemini-3-flash-preview")
    
    response = model.generate_content(prompt)

    answer = response.text

    sources = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        if source not in sources:
            sources.append(source)

    return answer, sources, results