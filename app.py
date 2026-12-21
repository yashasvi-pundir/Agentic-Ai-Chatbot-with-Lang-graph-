from backend import (
    chatbot,
    ingest_rag_document,
    generate_conversation_title,
    conversation_exists,
    save_conversation,
    touch_conversation,
    get_user_conversations,
    delete_conversation,
    delete_all_user_conversations,
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)
from langgraph.types import Command

import streamlit as st
import uuid
import tempfile
import os


def extract_text_content(content) -> str:
    """
    Normalize LangChain message content (str, list of content blocks, or dict)
    into plain text so Streamlit renders prose instead of raw JSON trees.
    """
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
                elif "content" in block and isinstance(block["content"], str):
                    parts.append(block["content"])
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)

    if isinstance(content, dict) and "text" in content:
        return str(content["text"])

    return str(content) if content is not None else ""


# ========================= Per-User Session Isolation =========================

def get_or_create_user_id() -> str:
    """
    Keep each visitor's history private using a unique `uid` in the URL query params.
    - New visitors opening the base URL get a brand-new private `uid`.
    - Refreshing the browser keeps the same `uid` and their saved conversations.
    """
    raw_uid = st.query_params.get("uid")
    if isinstance(raw_uid, list):
        raw_uid = raw_uid[0] if raw_uid else None

    if raw_uid:
        cleaned = "".join(
            ch for ch in str(raw_uid) if ch.isalnum() or ch in ("-", "_")
        )[:32]
        if cleaned:
            return cleaned

    new_uid = uuid.uuid4().hex[:12]
    st.query_params["uid"] = new_uid
    return new_uid


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def reset_chat() -> None:
    """Start a fresh conversation without adding an empty entry to the sidebar."""
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["pending_hitl"] = None


def load_conversation(thread_id: str):
    """Load saved LangGraph messages for the selected thread."""
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id,
                "user_id": st.session_state["user_id"],
            }
        }
    )
    return state.values.get("messages", [])


# ========================= HITL Helper Functions =========================

def get_pending_interrupt(thread_id: str):
    """Return the first unresolved LangGraph interrupt for a thread, or None."""
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": st.session_state["user_id"],
        }
    }

    try:
        state_snapshot = chatbot.get_state(config)

        direct_interrupts = getattr(state_snapshot, "interrupts", ()) or ()
        if direct_interrupts:
            return direct_interrupts[0]

        tasks = getattr(state_snapshot, "tasks", ()) or ()
        for task in tasks:
            task_interrupts = getattr(task, "interrupts", ()) or ()
            if task_interrupts:
                return task_interrupts[0]
    except Exception:
        return None

    return None


def save_pending_interrupt(thread_id: str, interrupt_object) -> None:
    st.session_state["pending_hitl"] = {
        "thread_id": thread_id,
        "prompt": str(interrupt_object.value),
    }


def sync_pending_interrupt(thread_id: str) -> None:
    pending_interrupt = get_pending_interrupt(thread_id)

    if pending_interrupt is not None:
        save_pending_interrupt(thread_id, pending_interrupt)
    else:
        current_pending = st.session_state.get("pending_hitl")
        if (
            current_pending is not None
            and current_pending.get("thread_id") == thread_id
        ):
            st.session_state["pending_hitl"] = None


def resume_hitl_execution(decision: str) -> None:
    pending_hitl = st.session_state.get("pending_hitl")
    if not pending_hitl:
        st.warning("There is no pending action to approve or reject.")
        return

    interrupted_thread_id = pending_hitl["thread_id"]
    user_id = st.session_state["user_id"]

    resume_config = {
        "configurable": {
            "thread_id": interrupted_thread_id,
            "user_id": user_id,
        },
        "metadata": {
            "thread_id": interrupted_thread_id,
            "user_id": user_id,
        },
        "run_name": "hitl_resume_trace",
    }

    try:
        with st.chat_message("assistant"):
            status_holder = {
                "box": st.status(
                    "🔄 Resuming the requested action...",
                    expanded=True,
                )
            }

            def resumed_ai_only_stream():
                for message_chunk, metadata in chatbot.stream(
                    Command(resume=decision),
                    config=resume_config,
                    stream_mode="messages",
                ):
                    if isinstance(message_chunk, ToolMessage):
                        tool_name = getattr(message_chunk, "name", "tool")
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                    if isinstance(message_chunk, AIMessage):
                        chunk_text = extract_text_content(message_chunk.content)
                        if chunk_text:
                            yield chunk_text

            resumed_ai_message = st.write_stream(resumed_ai_only_stream())

            next_interrupt = get_pending_interrupt(interrupted_thread_id)
            if next_interrupt is not None:
                save_pending_interrupt(interrupted_thread_id, next_interrupt)
                status_holder["box"].update(
                    label="⚠️ Another approval is required",
                    state="complete",
                    expanded=False,
                )
            else:
                st.session_state["pending_hitl"] = None
                status_holder["box"].update(
                    label="✅ Action completed",
                    state="complete",
                    expanded=False,
                )

        if resumed_ai_message:
            st.session_state["message_history"].append(
                {
                    "role": "assistant",
                    "content": extract_text_content(resumed_ai_message),
                }
            )

        touch_conversation(interrupted_thread_id, user_id)
        st.rerun()

    except Exception as error:
        st.error(f"Could not resume the requested action: {error}")


# ========================= Page Configuration & State =========================

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
)

st.title("Agentic Chatbot with LangGraph")

current_user_id = get_or_create_user_id()

# Reset local UI state if a different user_id is loaded in the URL
if st.session_state.get("user_id") != current_user_id:
    st.session_state["user_id"] = current_user_id
    reset_chat()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None

sync_pending_interrupt(st.session_state["thread_id"])


# ========================= Sidebar Conversation Manager =========================

st.sidebar.title("My Conversations")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

user_conversations = get_user_conversations(st.session_state["user_id"])

if not user_conversations:
    st.sidebar.caption("No saved conversations yet. Send a message to start one.")
else:
    st.sidebar.divider()

    for conv in user_conversations:
        conv_id = conv["thread_id"]
        conv_title = conv["title"]
        is_active = conv_id == st.session_state["thread_id"]

        col_title, col_delete = st.sidebar.columns([0.82, 0.18])

        with col_title:
            if st.button(
                conv_title,
                key=f"open_{conv_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["thread_id"] = conv_id
                messages = load_conversation(conv_id)

                temp_messages = []
                for message in messages:
                    if isinstance(message, HumanMessage):
                        role = "user"
                    elif isinstance(message, AIMessage):
                        role = "assistant"
                    else:
                        continue

                    text_content = extract_text_content(message.content)
                    if text_content.strip():
                        temp_messages.append(
                            {
                                "role": role,
                                "content": text_content,
                            }
                        )

                st.session_state["message_history"] = temp_messages
                sync_pending_interrupt(conv_id)
                st.rerun()

        with col_delete:
            if st.button(
                "🗑️",
                key=f"del_{conv_id}",
                help=f"Delete '{conv_title}'",
                use_container_width=True,
            ):
                delete_conversation(conv_id, st.session_state["user_id"])
                if is_active:
                    reset_chat()
                st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("🗑️ Clear All History", use_container_width=True):
        delete_all_user_conversations(st.session_state["user_id"])
        reset_chat()
        st.rerun()


# ========================= Main Chat Interface =========================

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(extract_text_content(message["content"]))


# ========================= HITL Approval Interface =========================

pending_hitl = st.session_state.get("pending_hitl")
current_thread_has_pending_hitl = (
    pending_hitl is not None
    and pending_hitl.get("thread_id") == st.session_state["thread_id"]
)

if current_thread_has_pending_hitl:
    st.warning(
        "🧑 Human approval required\n\n"
        f"{pending_hitl['prompt']}"
    )

    approve_column, reject_column = st.columns(2)

    with approve_column:
        if st.button(
            "✅ Approve Purchase",
            key=f"approve_{st.session_state['thread_id']}",
            type="primary",
            use_container_width=True,
        ):
            resume_hitl_execution("yes")

    with reject_column:
        if st.button(
            "❌ Reject Purchase",
            key=f"reject_{st.session_state['thread_id']}",
            use_container_width=True,
        ):
            resume_hitl_execution("no")


# ========================= Fixed Chat Input with PDF Upload =========================

submission = st.chat_input(
    "Type here",
    accept_file=True,
    file_type=["pdf"],
    disabled=current_thread_has_pending_hitl,
)

user_input = None

if submission:
    user_input = submission.text
    uploaded_files = submission.files

    if uploaded_files:
        uploaded_pdf = uploaded_files[0]
        temporary_file_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf",
            ) as temporary_file:
                temporary_file.write(uploaded_pdf.getvalue())
                temporary_file_path = temporary_file.name

            with st.spinner(f"Processing {uploaded_pdf.name}..."):
                ingest_rag_document(
                    temporary_file_path,
                    user_id=st.session_state["user_id"],
                )

            st.toast(
                f"{uploaded_pdf.name} processed successfully.",
                icon="✅",
            )

        except Exception as error:
            st.error(f"PDF processing failed: {error}")

        finally:
            if temporary_file_path and os.path.exists(temporary_file_path):
                os.remove(temporary_file_path)


if user_input:
    user_id = st.session_state["user_id"]
    thread_id = st.session_state["thread_id"]

    # Create a named conversation entry on the first message, or bump updated_at
    is_new_conversation = not conversation_exists(thread_id, user_id)
    if is_new_conversation:
        conversation_title = generate_conversation_title(user_input)
        save_conversation(thread_id, user_id, conversation_title)
    else:
        touch_conversation(thread_id, user_id)

    st.session_state["message_history"].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        },
        "metadata": {
            "thread_id": thread_id,
            "user_id": user_id,
        },
        "run_name": "chat_trace",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …",
                            expanded=True,
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    chunk_text = extract_text_content(message_chunk.content)
                    if chunk_text:
                        yield chunk_text

            pending_interrupt = get_pending_interrupt(thread_id)
            if pending_interrupt is not None:
                save_pending_interrupt(thread_id, pending_interrupt)
                yield (
                    "\n\n⚠️ This stock purchase requires your approval. "
                    "Use the Approve Purchase or Reject Purchase "
                    "button below."
                )

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            if get_pending_interrupt(thread_id) is not None:
                status_holder["box"].update(
                    label="⏸️ Waiting for human approval",
                    state="complete",
                    expanded=False,
                )
            else:
                status_holder["box"].update(
                    label="✅ Tool finished",
                    state="complete",
                    expanded=False,
                )

    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": extract_text_content(ai_message),
        }
    )

    # Rerun immediately if this was a newly titled chat (to show it in the sidebar)
    # or if a HITL approval prompt needs to be rendered.
    has_hitl = (
        st.session_state.get("pending_hitl") is not None
        and st.session_state["pending_hitl"].get("thread_id") == thread_id
    )
    if is_new_conversation or has_hitl:
        st.rerun()