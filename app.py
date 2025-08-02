# app.py

from flask import Flask, request, jsonify
from retriever import retrieve_relevant
from llm import query_llm

app = Flask(__name__)

@app.route("/query", methods=["POST"])
def query():
    data = request.get_json()

    if not data or "question" not in data:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    question = data["question"]

    try:
        chunks = retrieve_relevant(question)
        answer = query_llm(question, chunks)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
