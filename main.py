import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv
import uuid
import os
import datetime
import asyncio

from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGSearchResult, RAGUpsertResult, RAGChunkAndSrc
from google import genai

load_dotenv()

# -------------------- Gemini Config --------------------
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_LLM_MODEL = "gemini-2.5-flash"

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_KEY)

# -------------------- Inngest Client --------------------
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

# -------------------- Ingest PDF --------------------
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    throttle=inngest.Throttle(limit=2, period=datetime.timedelta(minutes=1)),
    rate_limit=inngest.RateLimit(limit=1, period=datetime.timedelta(hours=4), key="event.data.source_id")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vecs = embed_texts(chunks)  # Gemini embeddings (sync call)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()

# -------------------- Query PDF --------------------
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]  # Gemini embeddings
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])

    async def generate_answer(prompt: str) -> str:
        """
        Robust generator: prefer client.models.generate_content (modern),
        fall back to chat endpoint shape if needed. Use to_thread to avoid
        blocking the event loop for sync SDK methods.
        """
        # Build a single prompt containing the system instruction + user content
        combined_prompt = (
            "You answer questions using only the provided context.\n\n"
            + prompt
        )

        # Try modern models.generate_content (sync) run in a thread
        try:
            resp = await asyncio.to_thread(
                client.models.generate_content,
                GEMINI_LLM_MODEL,  # some SDKs accept positional model
                combined_prompt
            )
            # Try common attributes for returned text
            text = getattr(resp, "text", None) or getattr(resp, "output_text", None)
            if text:
                return text.strip()
        except AttributeError:
            # client.models.generate_content doesn't exist on this SDK version -> fall back
            pass
        except TypeError:
            # signature mismatch; try named args
            try:
                resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=GEMINI_LLM_MODEL,
                    contents=combined_prompt,
                    # If your SDK supports these direct runtime kwargs:
                    # temperature=0.2, max_output_tokens=1024
                )
                text = getattr(resp, "text", None) or getattr(resp, "output_text", None)
                if text:
                    return text.strip()
            except Exception:
                pass
        except Exception:
            # any other error: try fallback chat method below
            pass

        # Fallback: try chats.create with history (sync call executed in a thread)
        try:
            history = [
                {"author": "system", "content": {"type": "text", "text": "You answer questions using only the provided context."}},
                {"author": "user", "content": {"type": "text", "text": combined_prompt}}
            ]
            chat_obj = await asyncio.to_thread(
                client.chats.create,
                model=GEMINI_LLM_MODEL,
                history=history
            )
            # some SDKs return a chat object; try to fetch message directly
            # many chat objects have `.last_response` or `.send_message`
            text = None
            if hasattr(chat_obj, "last_response"):
                text = getattr(chat_obj.last_response, "text", None) or getattr(chat_obj.last_response, "output_text", None)
            if not text and hasattr(chat_obj, "send_message"):
                resp2 = await asyncio.to_thread(chat_obj.send_message, combined_prompt)
                text = getattr(resp2, "text", None) or getattr(resp2, "output_text", None)
            if text:
                return text.strip()
        except Exception:
            # final fallback: try a generic `client.chats.create` with "messages" (older SDK shapes)
            try:
                messages = [
                    {"role": "system", "content": "You answer questions using only the provided context."},
                    {"role": "user", "content": combined_prompt}
                ]
                resp3 = await asyncio.to_thread(
                    client.chats.create,
                    model=GEMINI_LLM_MODEL,
                    messages=messages
                )
                text = getattr(resp3, "text", None) or getattr(resp3, "output_text", None)
                if text:
                    return text.strip()
            except Exception as e:
                # If everything fails, raise an informative error
                raise RuntimeError("Failed to call GenAI SDK with known method patterns; check google-genai package version and refactor to match SDK.") from e

        # If we still didn't get text, raise
        raise RuntimeError("Failed to get generated text from the GenAI SDK using available fallbacks.")

    # Gemini returns text here
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    # Step 1: Search relevant contexts
    found = await ctx.step.run("embed-and-search", lambda: _search(question, top_k), output_type=RAGSearchResult)

    # Step 2: Build prompt for LLM
    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the context above."
    )

    # Step 3: Generate answer with Gemini LLM
    answer_text = await ctx.step.run("llm-answer", lambda: generate_answer(user_content))

    return {
        "answer": answer_text,
        "sources": found.sources,
        "num_contexts": len(found.contexts)
    }

# -------------------- FastAPI App --------------------
app = FastAPI()
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
