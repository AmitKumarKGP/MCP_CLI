from mcp.server.fastmcp import FastMCP
from pydantic import Field
from mcp.server.fastmcp.prompts import base
from typing import List

mcp = FastMCP("DocumentMCP", log_level="ERROR")


docs = {
    "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
    "report.pdf": "The report details the state of a 20m condenser tower.",
    "financials.docx": "These financials outline the project's budget and expenditures.",
    "outlook.pdf": "This document presents the projected future performance of the system.",
    "plan.md": "The plan outlines the steps for the project's implementation.",
    "spec.txt": "These specifications define the technical requirements for the equipment.",
}

# TODO: Write a tool to read a doc
@mcp.tool(
    name = "read_doc",
    description = "Read the document and return the contents"
)

def read_doc(
    doc_id: str = Field(description = "Id of the document to be read")
) -> str:

    if doc_id not in docs:
        raise ValueError(f"Document {doc_id} not found")
    
    return docs[doc_id]
 


# TODO: Write a tool to edit a doc


@mcp.tool(
    name = "edit_doc",
    description = "Edit the document and return the new contents"
)

def edit_doc(
    doc_id: str =  Field(description = "Id of the document to be edited"),
    new_content: str =Field(description = "New content of the document")
) -> str:

    if doc_id not in docs:
        raise ValueError(f"Document {doc_id} not found")
    
    docs[doc_id] = new_content

    return f"Document {doc_id} has been edited"

# TODO: Write a resource to return all doc id's

@mcp.resource(
    name = "get doc ids",
    description = "Get all document ids",
    uri = "docs://documents",
    mime_type = "application/json"
)

def get_doc_ids() -> list[str]:
    return [doc_id for doc_id in docs.keys()]

# TODO: Write a resource to return the contents of a particular doc

@mcp.resource(
    name = "get doc contents",
    description = "Get the contents of a particular document",
    uri = "docs://documents/{doc_id}",
    mime_type = "text/markdown"
)

def get_doc_contents(
    doc_id: str = Field(description = "Id of the document to be read")
) -> str:

    if doc_id not in docs:
        raise ValueError(f"Document {doc_id} not found")
    
    return docs[doc_id]

# TODO: Write a prompt to rewrite a doc in markdown format

@mcp.prompt(
    name = "rewrite doc in markdown",
    description = "Rewrite the document in markdown format"
)

def rewrite_doc_in_markdown(
    doc_id: str = Field(description = "Id of the document to be rewritten")
) -> List[base.UserMessage]:

    if doc_id not in docs:
        raise ValueError(f"Document {doc_id} not found")
    prompt = "You are a helpful assistant that rewrites documents in markdown format. The document to be rewritten is: {doc_id}"
    
    return [base.UserMessage(content = prompt)]

# TODO: Write a prompt to summarize a doc


if __name__ == "__main__":
    mcp.run(transport="stdio")
