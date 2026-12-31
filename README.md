# Module 3 – AI Chat Application

A dark-themed conversational AI application built with Streamlit and Google's
official Gemini API SDK. It demonstrates LLM API integration, conversation
context, configurable generation, structured JSON output, and token usage
reporting for the Codomax Digital Solutions Generative AI Internship.

## Problem statement

This project provides a practical, interactive interface for exploring how a
large language model can power a conversational application. Users can guide
the assistant's behavior, continue a conversation with context, and request
machine-readable JSON without exposing API credentials in source code.

## Features

- Chat interface using Streamlit's chat components.
- Conversation history with recent context sent to Gemini.
- Editable system instructions kept separate from user messages.
- Gemini 2.5 Flash (default) and Gemini 2.5 Pro model selection.
- Temperature and maximum response length controls.
- Optional JSON response mode using Gemini's JSON MIME configuration, with
  Python JSON validation and formatted display.
- Prompt, response, and total token counts when Gemini provides usage metadata.
- Clear Chat control and helpful API, authentication, quota, and connection
  error messages.
- API key loaded from a local `.env` file, not hardcoded in the application.

## Technologies

- Python
- Streamlit
- Google GenAI Python SDK (`google-genai`)
- `python-dotenv`

## Project structure

```text
Module-3-AI-Chat-Application/
├── app.py
├── requirements.txt
├── .env                 # Local API key; do not commit
├── .gitignore
└── README.md
```

## Installation

1. Use Python 3.10 or newer.
2. Open a terminal in the project directory.
3. (Recommended) Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Configure the API key

Create or update `.env` in the project root:

```dotenv
GEMINI_API_KEY=your_google_gemini_api_key
```

Get an API key through Google AI Studio. Keep the key private; `.env` is
excluded from version control. Restart Streamlit after changing the key.

## Run the application

```powershell
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`) to open in a
browser.

## Using and testing the features

1. **Chat and conversation context:** Send a message, then ask a follow-up that
   refers to it. The most recent 20 messages are used as model context.
2. **System instructions:** Change the sidebar instructions and send a message
   to observe how they guide the assistant. They are sent as Gemini system
   instructions, not as user chat messages.
3. **Generation settings:** Select a model and adjust temperature or maximum
   response length. Lower temperatures generally produce more predictable
   replies.
4. **JSON mode:** Enable **JSON response mode** and request a structured result,
   such as “Return an object with a title and three suggestions.” Valid JSON is
   rendered in a formatted viewer; invalid JSON is surfaced for inspection.
5. **Token usage:** After a successful response, inspect the sidebar for
   prompt, response, and total token counts. Missing metadata is shown as
   “Not available.”
6. **Clear Chat:** Click **Clear chat** to remove displayed history and reset
   the latest usage values.
7. **Error handling:** An invalid key, exhausted quota, or unavailable service
   displays an actionable message instead of terminating the app.

Gemini API usage may incur charges depending on your account, selected model,
and applicable Google pricing and quota.

## Screenshots

Add screenshots of the main chat, settings sidebar, and JSON response mode here
when available.

## Future enhancements

- Persist conversations across browser sessions.
- Add conversation export and multiple named chats.
- Support file or image input where available from the selected model.
- Display per-conversation usage summaries.
- Add automated tests for Gemini response and error handling.
