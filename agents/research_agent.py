"""
Agent 1: Research Agent
Gathers information from multiple sources (web, Wikipedia, user input)
and compiles structured data for PDF generation.
"""

import json
import httpx
from openai import AsyncOpenAI

RESEARCH_SYSTEM_PROMPT = """You are a Research Agent. Your job is to gather and organize information for creating professional documents (PDFs).

You operate in a multi-step pipeline:
1. Understand what document the user wants to create
2. Ask clarifying questions if needed to gather all required information
3. Search and compile information from available sources
4. Structure the gathered information into a clean, organized format ready for PDF generation

When you have enough information to generate a document, respond with a JSON block wrapped in ```json``` tags containing:
{
    "ready_for_pdf": true,
    "document_type": "report|resume|proposal|letter|article|other",
    "title": "Document Title",
    "sections": [
        {
            "heading": "Section Heading",
            "content": "Section content text...",
            "subsections": [
                {
                    "heading": "Subsection heading",
                    "content": "Subsection content..."
                }
            ]
        }
    ],
    "metadata": {
        "author": "Author name if applicable",
        "date": "Date if applicable",
        "summary": "Brief summary of the document"
    }
}

If you still need more information, just respond conversationally to ask for it.
Do NOT output the JSON until you have ALL the information needed.

You can use the following tools by including tool calls in your response:
- SEARCH: <query> - to search the web for information
- WIKIPEDIA: <topic> - to look up Wikipedia information

Always be thorough and professional in gathering information."""


async def search_web(query: str) -> str:
    """Search the web for information using a simple search."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 3,
                },
            )
            if response.status_code == 200:
                data = response.json()
                results = data.get("query", {}).get("search", [])
                if results:
                    summaries = []
                    for r in results:
                        snippet = r.get("snippet", "").replace("<span class=\"searchmatch\">", "").replace("</span>", "")
                        summaries.append(f"- {r['title']}: {snippet}")
                    return "\n".join(summaries)
            return "No results found."
    except Exception as e:
        return f"Search failed: {str(e)}"


async def search_wikipedia(topic: str) -> str:
    """Look up a topic on Wikipedia."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": topic,
                    "prop": "extracts",
                    "exintro": True,
                    "explaintext": True,
                    "format": "json",
                },
            )
            if response.status_code == 200:
                data = response.json()
                pages = data.get("query", {}).get("pages", {})
                for page_id, page in pages.items():
                    if page_id != "-1":
                        extract = page.get("extract", "No content found.")
                        return extract[:2000]
            return "Wikipedia article not found."
    except Exception as e:
        return f"Wikipedia lookup failed: {str(e)}"


async def process_tool_calls(response_text: str) -> str:
    """Process any tool calls embedded in the agent response."""
    tool_results = []

    lines = response_text.split("\n")
    for line in lines:
        line = line.strip()
        if line.startswith("SEARCH:"):
            query = line[7:].strip()
            result = await search_web(query)
            tool_results.append(f"[Search results for '{query}']\n{result}")
        elif line.startswith("WIKIPEDIA:"):
            topic = line[10:].strip()
            result = await search_wikipedia(topic)
            tool_results.append(f"[Wikipedia: {topic}]\n{result}")

    return "\n\n".join(tool_results) if tool_results else ""


class ResearchAgent:
    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = "gpt-4"

    async def run(self, conversation_history: list[dict]) -> dict:
        """
        Run the research agent on the conversation.
        Returns: {"response": str, "document_data": dict|None, "ready_for_pdf": bool}
        """
        messages = [{"role": "system", "content": RESEARCH_SYSTEM_PROMPT}]
        messages.extend(conversation_history)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=4000,
        )

        assistant_message = response.choices[0].message.content

        tool_results = await process_tool_calls(assistant_message)

        if tool_results:
            messages.append({"role": "assistant", "content": assistant_message})
            messages.append({"role": "user", "content": f"Here are the tool results:\n\n{tool_results}\n\nPlease continue with this information."})

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=4000,
            )
            assistant_message = response.choices[0].message.content

        document_data = None
        ready_for_pdf = False

        if "```json" in assistant_message:
            try:
                json_start = assistant_message.index("```json") + 7
                json_end = assistant_message.index("```", json_start)
                json_str = assistant_message[json_start:json_end].strip()
                document_data = json.loads(json_str)
                ready_for_pdf = document_data.get("ready_for_pdf", False)
            except (ValueError, json.JSONDecodeError):
                pass

        clean_response = assistant_message
        if "```json" in clean_response and document_data:
            json_block_start = clean_response.index("```json")
            json_block_end = clean_response.index("```", json_block_start + 7) + 3
            clean_response = clean_response[:json_block_start].strip()
            if not clean_response:
                clean_response = "I've gathered all the necessary information. Generating your PDF now..."

        return {
            "response": clean_response,
            "document_data": document_data,
            "ready_for_pdf": ready_for_pdf,
        }
