import asyncio
import sys
import os
from dotenv import load_dotenv
from contextlib import AsyncExitStack

from mcp_client import MCPClient
from core.claude import (
    Claude,
    OPENROUTER_DEFAULT_BASE_URL,
    OPENROUTER_DEFAULT_MODEL,
)

from core.cli_chat import CliChat
from core.cli import CliApp

load_dotenv()

anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
claude_model = os.getenv("CLAUDE_MODEL", "").strip()
openrouter_model = (
    os.getenv("OPENROUTER_MODEL", "").strip() or OPENROUTER_DEFAULT_MODEL
)
openrouter_base_url = (
    os.getenv("OPENROUTER_BASE_URL", "").strip() or OPENROUTER_DEFAULT_BASE_URL
)

if not anthropic_api_key and not openrouter_api_key:
    print(
        "Error: Set ANTHROPIC_API_KEY and/or OPENROUTER_API_KEY in .env",
        file=sys.stderr,
    )
    sys.exit(1)

if anthropic_api_key and not claude_model:
    print(
        "Error: CLAUDE_MODEL cannot be empty when ANTHROPIC_API_KEY is set. "
        "Update .env",
        file=sys.stderr,
    )
    sys.exit(1)


async def main():
    claude_service = Claude(
        primary_model=claude_model if anthropic_api_key else None,
        primary_api_key=anthropic_api_key or None,
        fallback_model=openrouter_model,
        fallback_api_key=openrouter_api_key or None,
        fallback_base_url=openrouter_base_url,
    )

    server_scripts = sys.argv[1:]
    clients = {}

    command, args = (
        ("uv", ["run", "mcp_server.py"])
        if os.getenv("USE_UV", "0") == "1"
        else ("python", ["mcp_server.py"])
    )

    async with AsyncExitStack() as stack:
        doc_client = await stack.enter_async_context(
            MCPClient(command=command, args=args)
        )
        clients["doc_client"] = doc_client

        for i, server_script in enumerate(server_scripts):
            client_id = f"client_{i}_{server_script}"
            client = await stack.enter_async_context(
                MCPClient(command="uv", args=["run", server_script])
            )
            clients[client_id] = client

        chat = CliChat(
            doc_client=doc_client,
            clients=clients,
            claude_service=claude_service,
        )

        cli = CliApp(chat)
        await cli.initialize()
        await cli.run()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
