"""Streamlit chat application powered by the Google Gemini API."""

import json
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


APP_TITLE = "AI Chat Assistant"
DEFAULT_MODEL = "gemini-2.5-flash"
MAX_CONTEXT_MESSAGES = 20

load_dotenv()


def initialize_session_state() -> None:
    """Set up chat and token-usage state for the current browser session."""
    defaults = {
        "messages": [],
        "last_usage": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_contents(messages: list[dict[str, str]]) -> list[types.Content]:
    """Convert recent chat messages to the roles expected by Gemini."""
    recent_messages = messages[-MAX_CONTEXT_MESSAGES:]
    if recent_messages and recent_messages[0]["role"] == "assistant":
        recent_messages = recent_messages[1:]

    return [
        types.Content(
            role="user" if message["role"] == "user" else "model",
            parts=[types.Part.from_text(text=message["content"])],
        )
        for message in recent_messages
    ]


def get_usage(response: Any) -> dict[str, int | None]:
    """Extract available token counts without assuming usage metadata exists."""
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return {"prompt": None, "response": None, "total": None}

    return {
        "prompt": getattr(metadata, "prompt_token_count", None),
        "response": getattr(metadata, "candidates_token_count", None),
        "total": getattr(metadata, "total_token_count", None),
    }


def format_token_count(count: int | None) -> str:
    return f"{count:,}" if count is not None else "Not available"


def get_api_error_message(error: errors.APIError) -> str:
    status = getattr(error, "code", None) or getattr(error, "status", None)
    error_details = f"{getattr(error, 'message', '')} {error}".lower()
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None

    invalid_key = "api key" in error_details and any(
        phrase in error_details
        for phrase in ("invalid", "not valid", "unauthenticated")
    )
    if status in (401, 403) or invalid_key:
        return (
            "Gemini rejected the API key. Check that `GEMINI_API_KEY` in your "
            "`.env` file is valid and enabled for the Gemini API."
        )
    if status == 429:
        return (
            "The Gemini API rate limit or quota has been reached. Wait a little "
            "and try again, or check your Google AI account quota."
        )
    if status is not None and status >= 500:
        return "Gemini is temporarily unavailable. Please try again shortly."

    return f"Gemini API request failed: {error}"


def generate_reply(
    messages: list[dict[str, str]],
    api_key: str,
    model: str,
    system_instruction: str,
    temperature: float,
    max_output_tokens: int,
    json_mode: bool,
) -> tuple[str, dict[str, int | None]]:
    config_values: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if system_instruction.strip():
        config_values["system_instruction"] = system_instruction.strip()
    if json_mode:
        config_values["response_mime_type"] = "application/json"

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_contents(messages),
        config=types.GenerateContentConfig(**config_values),
    )
    return response.text or "", get_usage(response)


def render_message(message: dict[str, str]) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("json_mode") == "true":
            try:
                st.json(json.loads(message["content"]))
            except json.JSONDecodeError:
                st.error("Gemini returned invalid JSON for this response.")
                st.code(message["content"], language="json")
        else:
            st.markdown(message["content"])


def render_sidebar() -> tuple[str, str, float, int, bool]:
    with st.sidebar:
        st.header("Chat settings")

        model = st.selectbox(
            "Gemini model",
            options=[DEFAULT_MODEL, "gemini-2.5-pro"],
            index=0,
            help="Flash is a fast, cost-effective model; Pro is suited to more complex tasks.",
        )
        system_instruction = st.text_area(
            "System instructions",
            value="You are a helpful, clear, and concise AI assistant.",
            help="These instructions guide the assistant and are kept separate from chat messages.",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="Lower values make responses more focused; higher values make them more varied.",
        )
        st.caption(
            "Temperature controls response randomness: lower is more predictable, "
            "higher is more creative."
        )
        max_output_tokens = st.slider(
            "Maximum response length (tokens)",
            min_value=256,
            max_value=8192,
            value=2048,
            step=256,
        )
        json_mode = st.toggle(
            "JSON response mode",
            value=False,
            help="Ask Gemini to return a JSON object and validate the result.",
        )

        st.divider()
        st.subheader("Latest successful response token usage")
        usage = st.session_state.last_usage
        usage_columns = st.columns(3)
        usage_columns[0].metric(
            "Prompt", format_token_count(usage["prompt"] if usage else None)
        )
        usage_columns[1].metric(
            "Response", format_token_count(usage["response"] if usage else None)
        )
        usage_columns[2].metric(
            "Total", format_token_count(usage["total"] if usage else None)
        )
        st.caption(
            "API usage may incur costs depending on your Google account, model, "
            "and current pricing."
        )

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_usage = None
            st.rerun()

    return model, system_instruction, temperature, max_output_tokens, json_mode


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="💬", layout="wide")
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(145deg, #0b1020 0%, #111827 55%, #101522 100%);
        }
        [data-testid="stSidebar"] {
            background-color: #0b1120;
            border-right: 1px solid #263247;
        }
        [data-testid="stChatMessage"] {
            border: 1px solid #263247;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
            background-color: rgba(22, 31, 48, 0.78);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background-color: rgba(37, 99, 235, 0.15);
            border-color: #315a9a;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background-color: rgba(22, 31, 48, 0.9);
            border-color: #35445c;
        }
        [data-testid="stChatInput"] {
            border-color: #35445c;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    initialize_session_state()
    model, system_instruction, temperature, max_output_tokens, json_mode = (
        render_sidebar()
    )

    st.title(APP_TITLE)
    st.markdown(
        "A conversational AI application powered by Google Gemini. "
        "Customize the assistant, tune generation, or request structured JSON."
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        st.warning(
            "Gemini API key not found. Add `GEMINI_API_KEY=your_key` to the "
            "project `.env` file, then restart the app."
        )

    for message in st.session_state.messages:
        render_message(message)

    prompt = st.chat_input("Send a message to the assistant...")
    if prompt is None:
        return

    prompt = prompt.strip()
    if not prompt:
        st.warning("Please enter a message before sending.")
        return
    if not api_key:
        st.error("Add your Gemini API key to `.env` before sending a message.")
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Gemini is thinking..."):
            try:
                reply, usage = generate_reply(
                    messages=st.session_state.messages,
                    api_key=api_key,
                    model=model,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    json_mode=json_mode,
                )
            except errors.APIError as error:
                st.error(get_api_error_message(error))
                return
            except (ConnectionError, TimeoutError):
                st.error(
                    "Could not connect to Gemini. Check your internet connection "
                    "and try again."
                )
                return
            except Exception as error:
                st.error(
                    "An unexpected error occurred while contacting Gemini "
                    f"({type(error).__name__}). Check your internet connection "
                    "and API configuration, then try again."
                )
                return

        if not reply.strip():
            st.error("Gemini returned an empty response. Please try again.")
            return

        if json_mode:
            try:
                parsed_reply = json.loads(reply)
            except json.JSONDecodeError:
                st.error(
                    "Gemini returned invalid JSON. Try rephrasing your request "
                    "or adjusting the system instructions."
                )
                st.code(reply, language="json")
            else:
                st.json(parsed_reply)
        else:
            st.markdown(reply)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "json_mode": "true" if json_mode else "false",
        }
    )
    st.session_state.last_usage = usage
    st.rerun()


if __name__ == "__main__":
    main()
