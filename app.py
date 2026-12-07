
import os
import json
import argparse

from dotenv import load_dotenv
from groq import Groq


# Load environment variables from .env
load_dotenv()
DEFAULT_MODEL = "openai/gpt-oss-20b"


# --------------------------------
# 1. Split knowledge into chunks
# --------------------------------

def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# --------------------------------
# 2. Retrieve relevant chunks
# --------------------------------

def retrieve_chunks(question, chunks, top_k=3):
    question_words = set(question.lower().split())

    scored_chunks = []

    for index, chunk in enumerate(chunks):
        chunk_words = set(chunk.lower().split())

        score = len(question_words.intersection(chunk_words))

        if score > 0:
            scored_chunks.append((score, index, chunk))

    scored_chunks.sort(reverse=True)

    return [
        (index, chunk)
        for score, index, chunk in scored_chunks[:top_k]
    ]


# --------------------------------
# 3. Ask Groq AI
# --------------------------------

def ask_groq(question, context=None, model=DEFAULT_MODEL):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    client = Groq(api_key=api_key)

    if context is not None:

        context_text = "\n\n".join(
            f"[Source chunk {index + 1}]\n{chunk}"
            for index, chunk in context
        )

        system_prompt = """
You are a helpful AI assistant using a mini-RAG system.

Answer the question using ONLY the supplied context.

If the answer is not available in the context,
clearly say that the knowledge file does not contain the answer.

Return ONLY valid JSON with these fields:
- answer: string
- sources: array of source chunk numbers
- mode: string
"""

        user_prompt = f"""
Context:
{context_text}

Question:
{question}
"""

    else:

        system_prompt = """
You are a helpful AI assistant.

Answer the user's question clearly and accurately.

Return ONLY valid JSON with these fields:
- answer: string
- sources: array
- mode: string
"""

        user_prompt = question

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.3,
        response_format={"type": "json_object"}
    )

    response_text = response.choices[0].message.content

    result = json.loads(response_text)

    result.setdefault("answer", "")
    result.setdefault("sources", [])

    result["mode"] = (
        "mini-rag" if context is not None else "direct"
    )

    return result


# --------------------------------
# 4. Main application
# --------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Claude Mini RAG - Powered by Groq"
    )

    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Enter your question"
    )

    parser.add_argument(
        "--knowledge",
        type=str,
        default=None,
        help="Path to your knowledge text file"
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Groq model name"
    )

    args = parser.parse_args()

    context = None

    # Load knowledge file when provided
    if args.knowledge:

        if not os.path.exists(args.knowledge):
            raise FileNotFoundError(
                f"Knowledge file not found: {args.knowledge}"
            )

        with open(
            args.knowledge,
            "r",
            encoding="utf-8"
        ) as file:
            knowledge_text = file.read()

        chunks = chunk_text(knowledge_text)

        context = retrieve_chunks(
            args.question,
            chunks,
            top_k=3
        )

    # Generate AI response
    result = ask_groq(
        question=args.question,
        context=context,
        model=args.model
    )

    # Display JSON response
    print("\n========== AI RESPONSE ==========\n")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n=================================\n")

    return 0


# --------------------------------
# 5. Run application
# --------------------------------

if __name__ == "__main__":
    raise SystemExit(main())
