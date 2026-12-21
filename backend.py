from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Any
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langgraph.types import interrupt, Command

import sqlite3
import threading
import math
import requests
import os
import re


load_dotenv()

DB_FILE = "chatbot.db"
FAISS_ROOT = "faiss_db"


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",  
    temperature=0.7
)

# Embeddings model
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


def _safe_user_id(user_id: str | None) -> str:
    """Sanitize user_id so it is safe to use as a folder name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(user_id or ""))
    return cleaned[:32] or "default"


def _extract_plain_text(content: Any) -> str:
    """Extract plain text from LangChain message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and "text" in block:
                    parts.append(str(block["text"]))
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if isinstance(content, dict) and "text" in content:
        return str(content["text"])
    return str(content) if content is not None else ""


# ========================= Per-user RAG =========================

def ingest_rag_document(file_path: str, user_id: str = "default") -> None:
    db_path = os.path.join(FAISS_ROOT, _safe_user_id(user_id))
    os.makedirs(db_path, exist_ok=True)

    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(db_path)


def get_retriever(user_id: str = "default"):
    db_path = os.path.join(FAISS_ROOT, _safe_user_id(user_id))
    index_file = os.path.join(db_path, "index.faiss")

    if not os.path.exists(index_file):
        return None

    vector_store = FAISS.load_local(
        folder_path=db_path,
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


@tool
def rag_tool(query: str, config: RunnableConfig) -> str:
    """
    Retrieve relevant information from the PDF document uploaded by the current user.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """
    user_id = (config or {}).get("configurable", {}).get("user_id", "default")
    retriever = get_retriever(user_id)

    if retriever is None:
        return "No PDF document has been uploaded yet. Please ask the user to upload a PDF first."

    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information was found in the PDF."

    formatted_documents = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(formatted_documents)


# ========================= Other Tools =========================

search_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """
    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
        }
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Calculation error: {str(e)}"


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=9MZO2JUBR7IFNTOI"
    r = requests.get(url, timeout=10)
    return r.json()


@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }


@tool
def get_current_weather(location: str) -> str:
    """
    Get the current real-time weather for a given city or location.

    Args:
        location: City or location name, for example:
                  "Dhaka", "London, UK", or "New York, US".

    Returns:
        A formatted current weather report.
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return (
            "Weather API key is missing. "
            "Set the OPENWEATHER_API_KEY environment variable."
        )

    try:
        geocoding_url = "https://api.openweathermap.org/geo/1.0/direct"
        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": api_key,
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10,
        )
        geo_response.raise_for_status()

        locations: list[dict[str, Any]] = geo_response.json()
        if not locations:
            return f"Could not find the location: {location}"

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]
        resolved_name = locations[0].get("name", location)
        country = locations[0].get("country", "")
        state = locations[0].get("state", "")

        weather_url = "https://api.openweathermap.org/data/2.5/weather"
        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric",
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10,
        )
        weather_response.raise_for_status()

        weather_data = weather_response.json()

        temperature = weather_data["main"]["temp"]
        feels_like = weather_data["main"]["feels_like"]
        humidity = weather_data["main"]["humidity"]
        pressure = weather_data["main"]["pressure"]
        description = weather_data["weather"][0]["description"]
        wind_speed = weather_data.get("wind", {}).get("speed", "N/A")
        visibility_meters = weather_data.get("visibility")

        visibility_km = (
            round(visibility_meters / 1000, 1)
            if visibility_meters is not None
            else "N/A"
        )

        location_parts = [resolved_name]
        if state:
            location_parts.append(state)
        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description.title()}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_speed} m/s\n"
            f"- Visibility: {visibility_km} km"
        )

    except requests.Timeout:
        return "The weather service request timed out. Please try again."
    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"
        if status_code == 401:
            return "The OpenWeather API key is invalid or inactive."
        return f"Weather API returned an HTTP error: {status_code}"
    except requests.RequestException as error:
        return f"Could not connect to the weather service: {error}"
    except (KeyError, TypeError, ValueError) as error:
        return f"Unexpected weather API response: {error}"


# Make tool list
tools = [search_tool, calculator, get_stock_price, get_current_weather, rag_tool, purchase_stock]
llm_with_tools = llm.bind_tools(tools)


# ========================= LangGraph Setup =========================

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    """LLM node that can answer directly or call an appropriate tool."""
    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"
            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `purchase_stock` when the user wants to purchase a stock.\n"
            "- Use `get_current_weather` when the user asks about current weather for a location.\n\n"
            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [system_message, *state["messages"]]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# Checkpointer (WAL mode supports concurrent Streamlit visitors safely)
conn = sqlite3.connect(database=DB_FILE, check_same_thread=False)
conn.execute("PRAGMA journal_mode=WAL;")
checkpoint = SqliteSaver(conn)
checkpoint.setup()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpoint)


# ========================= Per-User Conversation Metadata =========================

_db_lock = threading.Lock()


def _init_conversations_table() -> None:
    with _db_lock:
        with sqlite3.connect(DB_FILE, timeout=30) as meta_conn:
            meta_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            meta_conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                ON conversations (user_id, updated_at DESC)
                """
            )
            meta_conn.commit()


_init_conversations_table()


def generate_conversation_title(user_message: str) -> str:
    """Generate a short 3-5 word title from the first user message."""
    cleaned = " ".join(user_message.strip().split())
    fallback = (cleaned[:37] + "...") if len(cleaned) > 40 else (cleaned or "New Conversation")

    try:
        prompt = (
            "Generate a concise 3 to 5 word title for a chat conversation "
            "starting with this user message. Return ONLY the plain title "
            "with no quotes, markdown, emojis, or trailing punctuation.\n\n"
            f"User message: {cleaned[:300]}"
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        raw_title = _extract_plain_text(response.content).strip()
        # Take first non-empty line and strip quotes/markdown
        first_line = next((line.strip() for line in raw_title.splitlines() if line.strip()), "")
        title = first_line.strip("\"'`*# ").rstrip(".!?:;")
        if title:
            return title[:45]
    except Exception:
        pass

    return fallback


def conversation_exists(thread_id: str, user_id: str) -> bool:
    with _db_lock:
        with sqlite3.connect(DB_FILE, timeout=30) as meta_conn:
            row = meta_conn.execute(
                "SELECT 1 FROM conversations WHERE thread_id = ? AND user_id = ?",
                (thread_id, user_id),
            ).fetchone()
            return row is not None


def save_conversation(thread_id: str, user_id: str, title: str) -> None:
    with _db_lock:
        with sqlite3.connect(DB_FILE, timeout=30) as meta_conn:
            meta_conn.execute(
                """
                INSERT INTO conversations (thread_id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(thread_id) DO UPDATE SET
                    title = excluded.title,
                    updated_at = CURRENT_TIMESTAMP
                WHERE user_id = excluded.user_id
                """,
                (thread_id, user_id, title),
            )
            meta_conn.commit()


def touch_conversation(thread_id: str, user_id: str) -> None:
    with _db_lock:
        with sqlite3.connect(DB_FILE, timeout=30) as meta_conn:
            meta_conn.execute(
                """
                UPDATE conversations
                SET updated_at = CURRENT_TIMESTAMP
                WHERE thread_id = ? AND user_id = ?
                """,
                (thread_id, user_id),
            )
            meta_conn.commit()


def get_user_conversations(user_id: str) -> list[dict[str, str]]:
    """Return all conversations belonging to this user, newest activity first."""
    with _db_lock:
        with sqlite3.connect(DB_FILE, timeout=30) as meta_conn:
            rows = meta_conn.execute(
                """
                SELECT thread_id, title
                FROM conversations
                WHERE user_id = ?
                ORDER BY updated_at DESC, rowid DESC
                """,
                (user_id,),
            ).fetchall()

    return [{"thread_id": row[0], "title": row[1]} for row in rows]


def delete_conversation(thread_id: str, user_id: str) -> bool:
    """Delete a conversation and its LangGraph checkpoints if owned by user_id."""
    with _db_lock:
        with sqlite3.connect(DB_FILE, timeout=30) as meta_conn:
            cursor = meta_conn.execute(
                "DELETE FROM conversations WHERE thread_id = ? AND user_id = ?",
                (thread_id, user_id),
            )
            meta_conn.commit()

            if cursor.rowcount == 0:
                return False

            # Delete LangGraph checkpoint rows for this thread
            for table in ("checkpoints", "writes"):
                try:
                    meta_conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = ?",
                        (thread_id,),
                    )
                except sqlite3.OperationalError:
                    pass
            meta_conn.commit()

    return True


def delete_all_user_conversations(user_id: str) -> int:
    """Delete all conversations and checkpoints for a given user_id."""
    conversations = get_user_conversations(user_id)
    deleted_count = 0
    for conv in conversations:
        if delete_conversation(conv["thread_id"], user_id):
            deleted_count += 1
    return deleted_count