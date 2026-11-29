import logging
import os
import threading

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore

from src.helper import download_embeddings, load_llm
from src.prompt import system_prompt

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

DEFAULT_INDEX_NAME = "medicalbot-nemotron"
MAX_QUERY_LENGTH = 2000

_rag_chain = None
_chain_lock = threading.Lock()


def get_rag_chain():
    """Initialize and cache the Pinecone + NVIDIA RAG chain."""
    global _rag_chain
    if _rag_chain is not None:
        return _rag_chain

    with _chain_lock:
        if _rag_chain is not None:
            return _rag_chain

        if not os.getenv("PINECONE_API_KEY"):
            raise ValueError(
                "PINECONE_API_KEY not found. Set it in your .env file or environment."
            )

        index_name = os.getenv("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME)
        embedding = download_embeddings()
        docsearch = PineconeVectorStore.from_existing_index(
            index_name=index_name,
            embedding=embedding,
            text_key="text",
        )
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )
        llm = load_llm()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{input}"),
            ]
        )
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        _rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return _rag_chain


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    raw_message = payload.get("message")
    if not isinstance(raw_message, str) or not raw_message.strip():
        return jsonify({"error": "Please enter a medical question."}), 400

    query = raw_message.strip()
    if len(query) > MAX_QUERY_LENGTH:
        return jsonify(
            {"error": f"Question is too long (max {MAX_QUERY_LENGTH} characters)."}
        ), 400

    try:
        rag_chain = get_rag_chain()
        result = rag_chain.invoke({"input": query})
        answer = (result.get("answer") or "").strip()
        if not answer:
            answer = "I could not generate an answer for that question. Please try rephrasing."
        return jsonify({"response": answer})
    except ValueError as exc:
        logger.error("Configuration error during chat: %s", exc)
        return jsonify({"error": str(exc)}), 500
    except Exception:
        logger.exception("Unexpected error while processing chat request")
        return jsonify(
            {"error": "Unable to generate a response right now. Please try again."}
        ), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
