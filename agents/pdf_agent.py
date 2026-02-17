"""
Agent 2: PDF Agent
Takes structured document data and generates/modifies PDF documents.
Also handles user modification requests via chat.
"""

import json
import os
import uuid
from datetime import datetime

from openai import AsyncOpenAI
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


PDF_MODIFY_SYSTEM_PROMPT = """You are a PDF Modification Agent. You receive:
1. The current document structure (JSON)
2. A user request to modify the document

Your job is to output the MODIFIED document structure as JSON (wrapped in ```json``` tags) that reflects the user's requested changes.

Rules:
- Keep the same JSON structure format
- Only modify what the user asks to change
- You can add, remove, or edit sections and content
- Always preserve "ready_for_pdf": true
- Be precise and maintain professional document quality

Respond with a brief explanation of what you changed, followed by the updated JSON."""


class PDFGenerator:
    """Generates PDF files from structured document data."""

    def __init__(self, output_dir: str = "generated_pdfs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._setup_styles()

    def _setup_styles(self):
        """Set up custom PDF styles."""
        self.styles = getSampleStyleSheet()

        self.styles.add(ParagraphStyle(
            name="CustomTitle",
            parent=self.styles["Title"],
            fontSize=28,
            spaceAfter=30,
            textColor=HexColor("#1a1a2e"),
            fontName="Helvetica-Bold",
            alignment=TA_CENTER,
        ))

        self.styles.add(ParagraphStyle(
            name="CustomHeading",
            parent=self.styles["Heading1"],
            fontSize=18,
            spaceBefore=20,
            spaceAfter=12,
            textColor=HexColor("#16213e"),
            fontName="Helvetica-Bold",
            borderWidth=0,
            borderPadding=0,
        ))

        self.styles.add(ParagraphStyle(
            name="CustomSubHeading",
            parent=self.styles["Heading2"],
            fontSize=14,
            spaceBefore=14,
            spaceAfter=8,
            textColor=HexColor("#0f3460"),
            fontName="Helvetica-Bold",
        ))

        self.styles.add(ParagraphStyle(
            name="CustomBody",
            parent=self.styles["Normal"],
            fontSize=11,
            spaceBefore=4,
            spaceAfter=8,
            leading=16,
            textColor=HexColor("#2c2c2c"),
            fontName="Helvetica",
            alignment=TA_JUSTIFY,
        ))

        self.styles.add(ParagraphStyle(
            name="MetadataStyle",
            parent=self.styles["Normal"],
            fontSize=10,
            textColor=HexColor("#666666"),
            fontName="Helvetica-Oblique",
            alignment=TA_CENTER,
            spaceAfter=6,
        ))

    def generate(self, document_data: dict, session_id: str) -> str:
        """
        Generate a PDF from structured document data.
        Returns the file path of the generated PDF.
        """
        filename = f"{session_id}.pdf"
        filepath = os.path.join(self.output_dir, filename)

        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            rightMargin=1.2 * cm,
            leftMargin=1.2 * cm,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
        )

        story = []

        title = document_data.get("title", "Untitled Document")
        story.append(Spacer(1, 0.5 * inch))
        story.append(Paragraph(title, self.styles["CustomTitle"]))

        metadata = document_data.get("metadata", {})
        if metadata.get("author"):
            story.append(Paragraph(f"Author: {metadata['author']}", self.styles["MetadataStyle"]))
        if metadata.get("date"):
            story.append(Paragraph(f"Date: {metadata['date']}", self.styles["MetadataStyle"]))
        if metadata.get("summary"):
            story.append(Spacer(1, 0.15 * inch))
            story.append(Paragraph(f"<i>{metadata['summary']}</i>", self.styles["MetadataStyle"]))

        story.append(Spacer(1, 0.15 * inch))
        story.append(HRFlowable(
            width="100%",
            thickness=2,
            color=HexColor("#e94560"),
            spaceBefore=10,
            spaceAfter=20,
        ))

        sections = document_data.get("sections", [])
        for section in sections:
            heading = section.get("heading", "")
            content = section.get("content", "")

            if heading:
                story.append(Paragraph(heading, self.styles["CustomHeading"]))

            if content:
                paragraphs = content.split("\n\n")
                for para in paragraphs:
                    para = para.strip()
                    if para:
                        if para.startswith("- ") or para.startswith("• "):
                            bullet_items = para.split("\n")
                            for item in bullet_items:
                                item = item.strip().lstrip("-•").strip()
                                if item:
                                    story.append(Paragraph(
                                        f"•  {item}",
                                        self.styles["CustomBody"],
                                    ))
                        else:
                            story.append(Paragraph(para, self.styles["CustomBody"]))

            subsections = section.get("subsections", [])
            for subsection in subsections:
                sub_heading = subsection.get("heading", "")
                sub_content = subsection.get("content", "")

                if sub_heading:
                    story.append(Paragraph(sub_heading, self.styles["CustomSubHeading"]))

                if sub_content:
                    sub_paragraphs = sub_content.split("\n\n")
                    for para in sub_paragraphs:
                        para = para.strip()
                        if para:
                            story.append(Paragraph(para, self.styles["CustomBody"]))

            story.append(Spacer(1, 0.2 * inch))

        doc.build(story)
        return filepath


class PDFAgent:
    """Agent that handles PDF generation and modification requests."""

    def __init__(self, api_key: str, output_dir: str = "generated_pdfs"):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = "gpt-4"
        self.generator = PDFGenerator(output_dir)

    async def generate_pdf(self, document_data: dict, session_id: str) -> str:
        """Generate a PDF from document data. Returns file path."""
        return self.generator.generate(document_data, session_id)

    async def modify_document(
        self, current_document: dict, modification_request: str, conversation_history: list[dict]
    ) -> dict:
        """
        Process a modification request and return updated document data.
        Returns: {"response": str, "document_data": dict|None, "modified": bool}
        """
        messages = [
            {"role": "system", "content": PDF_MODIFY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Current document structure:\n```json\n{json.dumps(current_document, indent=2)}\n```\n\n"
                    f"User's modification request: {modification_request}"
                ),
            },
        ]

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.5,
            max_tokens=4000,
        )

        assistant_message = response.choices[0].message.content
        updated_document = None
        modified = False

        if "```json" in assistant_message:
            try:
                json_start = assistant_message.index("```json") + 7
                json_end = assistant_message.index("```", json_start)
                json_str = assistant_message[json_start:json_end].strip()
                updated_document = json.loads(json_str)
                modified = True
            except (ValueError, json.JSONDecodeError):
                pass

        clean_response = assistant_message
        if "```json" in clean_response and updated_document:
            json_block_start = clean_response.index("```json")
            json_block_end = clean_response.index("```", json_block_start + 7) + 3
            clean_response = (
                clean_response[:json_block_start].strip()
                + " "
                + clean_response[json_block_end:].strip()
            ).strip()
            if not clean_response:
                clean_response = "I've updated the document as requested. The PDF has been regenerated."

        return {
            "response": clean_response,
            "document_data": updated_document,
            "modified": modified,
        }
