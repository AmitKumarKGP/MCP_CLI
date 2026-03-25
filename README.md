# MCP Chat

MCP Chat is a command-line interface application that enables interactive chat capabilities with AI models through the Anthropic API. The application supports document retrieval, command-based prompts, and extensible tool integrations via the MCP (Model Control Protocol) architecture.

## Prerequisites

- Python 3.9+
- At least one of: Anthropic API key, or OpenRouter API key (fallback or primary)

## Setup

### Step 1: Configure the environment variables

1. Create or edit the `.env` file in the project root and verify that the following variables are set correctly:

**Anthropic (primary when set)**

```
ANTHROPIC_API_KEY=""   # Your Anthropic API key
CLAUDE_MODEL=""        # e.g. claude-sonnet-4-20250514 (required if ANTHROPIC_API_KEY is set)
```

**OpenRouter (fallback if Anthropic fails or is unset; or primary if Anthropic is unset)**

```
OPENROUTER_API_KEY=""       # Your OpenRouter API key
OPENROUTER_MODEL=""         # Optional; defaults to anthropic/claude-3.5-sonnet
OPENROUTER_BASE_URL=""      # Optional; defaults to https://openrouter.ai/api/v1 (OpenAI chat completions)
```

If `ANTHROPIC_API_KEY` is missing or empty, the app uses OpenRouter only via the **OpenAI-compatible** `chat/completions` API. If both keys are set, Anthropic Messages API is used first; on failure it retries once with OpenRouter and `OPENROUTER_MODEL` (e.g. `nvidia/nemotron-3-nano-30b-a3b:free`).

**Note:** Free OpenRouter models (`:free`) are often **rate-limited upstream** (HTTP 429). If that happens, wait and retry, switch model, use a paid route, or add provider keys under [OpenRouter integrations](https://openrouter.ai/settings/integrations). The client retries a few times with backoff on 429.

### Step 2: Install dependencies

#### Option 1: Setup with uv (Recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver.

1. Install uv, if not already installed:

```bash
pip install uv
```

2. Create and activate a virtual environment:

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:

```bash
uv pip install -e .
```

4. Run the project

```bash
uv run main.py
```

#### Option 2: Setup without uv

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install anthropic openai python-dotenv prompt-toolkit "mcp[cli]==1.8.0"
```

3. Run the project

```bash
python main.py
```

## Usage

### Basic Interaction

Simply type your message and press Enter to chat with the model.

### Document Retrieval

Use the @ symbol followed by a document ID to include document content in your query:

```
> Tell me about @deposition.md
```

### Commands

Use the / prefix to execute commands defined in the MCP server:

```
> /summarize deposition.md
```

Commands will auto-complete when you press Tab.

## Development

### Adding New Documents

Edit the `mcp_server.py` file to add new documents to the `docs` dictionary.

### Implementing MCP Features

To fully implement the MCP features:

1. Complete the TODOs in `mcp_server.py`
2. Implement the missing functionality in `mcp_client.py`

### Linting and Typing Check

There are no lint or type checks implemented.
