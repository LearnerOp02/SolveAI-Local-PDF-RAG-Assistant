
import gradio as gr

from pathlib import Path
from src.rag_pipeline import RAGPipeline


# ============================================================
# INITIALIZE RAG PIPELINE
# ============================================================

rag = RAGPipeline()


# ============================================================
# ERROR HANDLING
# ============================================================

def get_user_error_message(error):
    """Convert technical errors into readable UI messages."""

    message = str(error)
    lower_message = message.lower()

    if (
        "could not connect to ollama" in lower_message
        or "connection refused" in lower_message
        or "failed to connect" in lower_message
    ):
        return (
            "Ollama is not running or is not accessible. "
            "Please start Ollama and try again."
        )

    if "model" in lower_message and "not found" in lower_message:
        return message

    if "no extractable text" in lower_message:
        return (
            "No readable text was found in this PDF. "
            "It may contain scanned images instead of selectable text."
        )

    if "password-protected" in lower_message or "encrypted" in lower_message:
        return (
            "This PDF is password-protected. "
            "Please upload an unlocked PDF."
        )

    if "corrupted or invalid" in lower_message:
        return "This PDF appears to be corrupted or invalid."

    if isinstance(error, (ValueError, FileNotFoundError)):
        return message

    return (
        "An unexpected error occurred. "
        "Please check the application Terminal for details."
    )


# ============================================================
# CUSTOM CSS
# ============================================================

custom_css = """
.gradio-container {
    width: 100% !important;
    max-width: 1200px !important;
    margin: auto !important;
    padding: 20px !important;
}

.app-header {
    text-align: center;
    padding: 35px 20px;
    margin-bottom: 25px;
    border-radius: 18px;
    background: linear-gradient(135deg, #eef2ff, #f8fafc);
}

.app-header h1 {
    font-size: clamp(28px, 4vw, 38px);
    font-weight: 750;
    color: #3730a3;
    margin-bottom: 8px;
}

.app-header p {
    color: #475569;
    font-size: 15px;
}

.section-heading {
    margin-bottom: 20px;
}

.section-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 18px;
    min-width: 0;
}

.status-panel {
    border-radius: 10px;
    padding: 14px;
    background: var(--background-fill-secondary);
    overflow-wrap: anywhere;
}

.primary-button {
    font-weight: 600 !important;
    min-height: 45px !important;
}

.chatbot {
    min-width: 0 !important;
}

.footer {
    text-align: center;
    padding: 25px 15px;
    margin-top: 35px;
    color: #64748b;
    border-top: 1px solid var(--border-color-primary);
    font-size: 13px;
}

.footer strong {
    color: #3730a3;
    font-size: 18px;
}

@media (max-width: 900px) {
    .gradio-container {
        padding: 14px !important;
    }

    .section-card {
        padding: 16px;
    }
}

@media (max-width: 640px) {
    .gradio-container {
        padding: 8px !important;
    }

    .app-header {
        padding: 24px 12px;
        margin-bottom: 16px;
        border-radius: 12px;
    }

    .app-header h1 {
        font-size: 29px;
    }

    .app-header p {
        font-size: 13px;
    }

    .section-card {
        padding: 12px;
        margin-bottom: 12px;
    }

    .primary-button {
        min-height: 44px !important;
    }

    .footer {
        padding: 20px 10px;
        font-size: 12px;
    }
}
"""


# ============================================================
# SAFE DATABASE DISPLAY FUNCTIONS
# ============================================================

def get_document_choices():
    """Return dropdown choices without crashing the interface."""

    try:
        documents = rag.vector_store.list_documents()

        return [
            (
                f"{item['source']} ({item['document_id'][:12]})",
                item["document_id"]
            )
            for item in documents
        ]

    except Exception as error:
        print(f"Document choices error: {error}")
        return []


def get_database_status():
    """Return database statistics safely."""

    try:
        total_chunks = rag.vector_store.count_documents()
        documents = rag.vector_store.list_documents()

        return (
            f"**Total indexed documents:** {len(documents)}\n\n"
            f"**Total chunks in database:** {total_chunks}"
        )

    except Exception as error:
        print(f"Database status error: {error}")

        return (
            "**Database status unavailable.**\n\n"
            "Please check the application Terminal."
        )


def get_document_list():
    """Display indexed documents safely."""

    try:
        documents = rag.vector_store.list_documents()

        if not documents:
            return "No documents have been indexed yet."

        output = ["### Indexed Documents\n"]

        for index, document in enumerate(documents, start=1):

            output.append(
                f"**{index}. {document['source']}**\n"
                f"- Document ID: `{document['document_id'][:16]}`\n"
                f"- Pages: {document['pages']}\n"
                f"- Chunks: {document['chunks']}\n"
            )

        return "\n".join(output)

    except Exception as error:
        print(f"Document list error: {error}")

        return (
            "**Unable to load indexed documents.**\n\n"
            "Please check the application Terminal."
        )


def refresh_documents():
    """Refresh the document list, database status and dropdown."""

    return (
        get_document_list(),
        get_database_status(),
        gr.update(
            choices=get_document_choices(),
            value=None
        )
    )


def refresh_all_documents():
    """Load the latest database information when the page opens."""

    database_status = get_database_status()
    document_list = get_document_list()

    return (
        database_status,
        document_list,
        document_list,
        database_status,
        gr.update(
            choices=get_document_choices(),
            value=None
        )
    )


# ============================================================
# PDF UPLOAD AND PROCESSING
# ============================================================

def process_documents(files):

    if not files:
        return (
            "Please upload at least one PDF document.",
            get_database_status(),
            get_document_list(),
            gr.update(choices=get_document_choices(), value=None)
        )

    if not isinstance(files, list):
        files = [files]

    messages = []

    successful = 0
    duplicates = 0
    failed = 0

    for file_path in files:

        filename = (
            Path(str(file_path)).name
            if file_path
            else "Unknown file"
        )

        try:
            if not file_path:
                raise ValueError("Invalid file path.")

            if Path(str(file_path)).suffix.lower() != ".pdf":
                raise ValueError("Only PDF files are supported.")

            result = rag.ingest_pdf(file_path)

            if result["status"] == "duplicate":

                duplicates += 1

                messages.append(
                    f"**Duplicate detected: {result['source']}**\n"
                    "- This PDF is already indexed.\n"
                    "- No additional embeddings were generated."
                )

            else:

                successful += 1

                messages.append(
                    f"**Successfully processed: {result['source']}**\n"
                    f"- Pages: {result['pages_processed']}\n"
                    f"- Chunks: {result['chunks_created']}\n"
                    f"- Document ID: `{result['document_id'][:16]}`"
                )

        except Exception as error:

            failed += 1

            print(f"Upload error ({filename}): {error}")

            messages.append(
                f"**Failed: {filename}**\n"
                f"- {get_user_error_message(error)}"
            )

    status = (
        "### Upload Summary\n\n"
        f"- Newly indexed: {successful}\n"
        f"- Duplicates skipped: {duplicates}\n"
        f"- Failed: {failed}\n\n"
        + "\n\n".join(messages)
    )

    return (
        status,
        get_database_status(),
        get_document_list(),
        gr.update(
            choices=get_document_choices(),
            value=None
        )
    )


# ============================================================
# DOCUMENT DELETION
# ============================================================


def delete_document(document_id):
    """Delete only the selected document and refresh both tabs."""

    try:
        if not document_id:
            raise ValueError("Please select a document first.")

        documents_before = rag.vector_store.list_documents()

        selected_document = next(
            (
                item for item in documents_before
                if item["document_id"] == document_id
            ),
            None
        )

        if not selected_document:
            raise ValueError("The selected document was not found.")

        source = selected_document["source"]

        deleted_count = rag.vector_store.delete_by_document_id(
            document_id
        )

        if deleted_count == 0:
            status = f"No stored chunks found for **{source}**."
        else:
            status = (
                f"Successfully deleted **{source}**\n\n"
                f"- Deleted chunks: {deleted_count}\n"
                f"- Document ID: `{document_id[:16]}`"
            )

    except Exception as error:
        print(f"Document deletion error: {error}")
        status = (
            f"**Deletion failed:** {get_user_error_message(error)}"
        )

    # Refresh both tabs using the current database contents.
    return (
        status,
        get_document_list(),
        get_database_status(),
        gr.update(
            choices=get_document_choices(),
            value=None
        ),
        get_database_status(),
        get_document_list()
    )


def delete_and_refresh(document_id):
    """Handle the delete button and refresh all management outputs."""

    return delete_document(document_id)


# ============================================================
# CHAT AND CITATION FUNCTIONS
# ============================================================

def chat_with_documents(question, chat_history):
    """Handle questions, conversation history and citations."""

    history = list(chat_history or [])

    if not question or not question.strip():
        return question, history, history

    question = question.strip()

    try:

        result = rag.answer(
            question,
            chat_history=history
        )

        answer = result["answer"]
        citations = result.get("citations", [])

        if citations:

            citation_lines = [
                "\n\n---\n\n## Supporting References"
            ]

            for citation in citations:

                citation_id = citation["citation_id"]
                excerpt = citation["excerpt"]
                similarity = citation["similarity"]

                citation_lines.append(
                    f"\n### Citation [{citation_id}]\n"
                    f"**Retrieval similarity:** {similarity:.2f}%\n\n"
                    f"**Supporting passage:**\n\n"
                    f"> {excerpt.strip()}\n"
                )

                citation_lines.append("\n**Source documents:**")

                for source in citation["sources"]:

                    document_id = source.get("document_id")

                    if document_id:

                        citation_lines.append(
                            f"- **{source['source']}** "
                            f"(ID: `{document_id[:8]}`) "
                            f"— Page {source['page']}"
                        )

                    else:

                        citation_lines.append(
                            f"- **{source['source']}** "
                            f"— Page {source['page']}"
                        )

                citation_lines.append("\n")

            answer += "\n".join(citation_lines)

        else:

            answer += (
                "\n\n---\n\n"
                "**Supporting References:** "
                "No relevant document passages were retrieved."
            )

        updated_history = history + [
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]

        return "", updated_history, updated_history

    except Exception as error:

        print(f"Chat error: {error}")

        error_message = get_user_error_message(error)

        display_history = history + [
            {
                "role": "assistant",
                "content": (
                    "**Unable to process your question.**\n\n"
                    f"{error_message}\n\n"
                    "Please try again."
                )
            }
        ]

        # Keep the original history unchanged so the error
        # does not become part of the conversation context.
        return question, display_history, history


def clear_chat():
    """Clear the current session's conversation."""

    return "", [], []


# ============================================================
# BUILD GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="SolveAI - Local Document Assistant",
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css
) as demo:

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    gr.HTML(
        """
        <div class="app-header">
            <h1>SolveAI</h1>
            <p><strong>Your Intelligent Local PDF Assistant</strong></p>
            <p>
                Upload documents, explore their contents,
                ask questions and discover useful information.
            </p>
            <p>
                Powered by Ollama, Qwen 2.5 3B and ChromaDB
            </p>
        </div>
        """
    )

    # ========================================================
    # TAB 1: UPLOAD DOCUMENTS
    # ========================================================

    with gr.Tab("Upload Documents"):

        gr.Markdown(
            """
            ## Upload your documents

            Add PDF files to your local knowledge base. SolveAI
            extracts their content, creates searchable chunks,
            and indexes them for question answering.
            """,
            elem_classes="section-heading"
        )

        with gr.Group(elem_classes="section-card"):

            gr.Markdown(
                """
                ### Select PDF files

                Drag and drop your PDFs below or browse your Mac.

                - Supported format: PDF (.pdf)
                - Multiple files can be uploaded together.
                - Exact duplicate documents are automatically detected.
                """
            )

            pdf_files = gr.File(
                label="Drop PDF files here",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath",
                height=220
            )

            process_button = gr.Button(
                "Process & Index Documents",
                variant="primary",
                elem_classes="primary-button"
            )

            gr.Markdown(
                "Processing happens locally using Ollama and ChromaDB."
            )

        gr.Markdown("### Processing Results")

        processing_status = gr.Markdown(
            value="Upload PDF files to get started.",
            elem_classes="status-panel"
        )

        gr.Markdown("### Knowledge Base Overview")

        database_status = gr.Markdown(
            value=get_database_status(),
            elem_classes="status-panel"
        )

        document_list_upload = gr.Markdown(
            value=get_document_list()
        )

    # ========================================================
    # TAB 2: CHAT WITH DOCUMENTS
    # ========================================================

    with gr.Tab("Chat with Documents"):

        gr.Markdown(
            """
            ## Chat with your documents

            Ask questions about your uploaded PDFs.
            Explore topics, understand concepts and ask follow-up questions.
            """,
            elem_classes="section-heading"
        )

        chat_history_state = gr.State(value=[])

        with gr.Group(elem_classes="section-card"):

            chatbot = gr.Chatbot(
                label="Conversation",
                type="messages",
                height=550,
                show_copy_button=True,
                placeholder=(
                    "Your conversation will appear here. "
                    "Start by asking a question about your documents."
                )
            )

            gr.Markdown(
                """
                **Suggested approach:** Start with a specific question.
                You can then ask follow-ups such as:

                - Explain this concept in simple terms.
                - What are its important techniques?
                - Summarize the key points.
                """
            )

            with gr.Row():

                question_input = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask something about your uploaded PDFs...",
                    lines=2,
                    max_lines=5,
                    scale=6,
                    container=True
                )

                ask_button = gr.Button(
                    "Send",
                    variant="primary",
                    scale=1,
                    elem_classes="primary-button"
                )

            with gr.Row():

                clear_button = gr.Button(
                    "Clear Conversation",
                    variant="secondary"
                )

        gr.Markdown(
            """
            **Privacy:** Your documents are processed locally using
            Ollama and ChromaDB. Chat history is maintained separately
            for each active session.
            """
        )

    # ========================================================
    # TAB 3: MANAGE DOCUMENTS
    # ========================================================

    with gr.Tab("Manage Documents"):

        gr.Markdown(
            """
            ## Manage your knowledge base

            Monitor indexed documents, review storage information
            and manage your local PDF collection.
            """,
            elem_classes="section-heading"
        )

        with gr.Group(elem_classes="section-card"):

            gr.Markdown("### Knowledge Base Overview")

            manage_database_status = gr.Markdown(
                value=get_database_status(),
                elem_classes="status-panel"
            )

            refresh_button = gr.Button(
                "Refresh Knowledge Base",
                variant="secondary"
            )

        with gr.Group(elem_classes="section-card"):

            gr.Markdown("### Indexed Documents")

            gr.Markdown(
                "Review the PDFs currently stored in your knowledge base."
            )

            manage_document_list = gr.Markdown(
                value=get_document_list()
            )

        with gr.Group(elem_classes="section-card"):

            gr.Markdown("### Delete a Document")

            gr.Markdown(
                """
                Select a document below to permanently remove
                its indexed content from the ChromaDB knowledge base.
                """
            )

            document_dropdown = gr.Dropdown(
                label="Select a document to delete",
                choices=get_document_choices(),
                interactive=True,
                value=None
            )

            delete_button = gr.Button(
                "Delete Selected Document",
                variant="stop"
            )

            delete_status = gr.Markdown(
                value="No document selected.",
                elem_classes="status-panel"
            )

    # ========================================================
    # FOOTER
    # ========================================================

    gr.HTML(
        """
        <div class="footer">
            <strong>SolveAI</strong>
            <br>
            Local AI-powered document intelligence
            <br>
            Powered by Ollama, Qwen 2.5 3B and ChromaDB
            <br><br>
            Your documents and AI models are processed locally.
        </div>
        """
    )

    # ========================================================
    # EVENT CONNECTIONS
    # ========================================================

    process_button.click(
        fn=process_documents,
        inputs=[pdf_files],
        outputs=[
            processing_status,
            database_status,
            document_list_upload,
            document_dropdown
        ]
    )

    ask_button.click(
        fn=chat_with_documents,
        inputs=[
            question_input,
            chat_history_state
        ],
        outputs=[
            question_input,
            chatbot,
            chat_history_state
        ]
    )

    question_input.submit(
        fn=chat_with_documents,
        inputs=[
            question_input,
            chat_history_state
        ],
        outputs=[
            question_input,
            chatbot,
            chat_history_state
        ]
    )

    clear_button.click(
        fn=clear_chat,
        inputs=[],
        outputs=[
            question_input,
            chatbot,
            chat_history_state
        ]
    )

    refresh_button.click(
        fn=refresh_documents,
        inputs=[],
        outputs=[
            manage_document_list,
            manage_database_status,
            document_dropdown
        ]
    )

    delete_button.click(
        fn=delete_and_refresh,
        inputs=[document_dropdown],
        outputs=[
            delete_status,
            manage_document_list,
            manage_database_status,
            document_dropdown,
            database_status,
            document_list_upload
        ]
    )


    # Refresh database information whenever the browser page loads.
    demo.load(
        fn=refresh_all_documents,
        inputs=[],
        outputs=[
            database_status,
            document_list_upload,
            manage_document_list,
            manage_database_status,
            document_dropdown
        ]
    )



# ============================================================
# LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True
    )
