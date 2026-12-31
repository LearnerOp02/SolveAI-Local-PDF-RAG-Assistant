import html
import os
import queue
import re
import threading
import time
from pathlib import Path

# Gradio reads this on import. Without it, every start reports usage
# data and looks up the public IP address.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

try:
    import gradio as gr
    from gradio.utils import get_upload_folder
except ModuleNotFoundError:
    raise SystemExit(
        "SolveAI's packages are not installed for this Python.\n"
        "Start it with ./run.sh (first time: ./setup.sh)."
    )

from config import MAX_PDF_SIZE_MB
from src.rag_pipeline import RAGPipeline


# Pause between screen updates while an answer is being written.
REDRAW_SECONDS = 0.08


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

    if "did not respond within" in lower_message:
        return (
            "The model did not respond in time. Check that Ollama is "
            "working, then try again."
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
# SAFE DISPLAY OF UNTRUSTED TEXT
# ============================================================

def show_as_text(text):
    """
    Escape text from a PDF so that the chat displays it literally.

    Otherwise a PDF could contain an image link that makes the browser
    contact a server as soon as the passage is shown.
    """

    escaped = html.escape(str(text), quote=False)
    escaped = re.sub(r"([\\`*_\[\]~$|])", r"\\\1", escaped)

    # Markers that only matter at the start: headings, quotes and lists.
    escaped = re.sub(r"^(\s*)([#+-])", r"\1\\\2", escaped)
    escaped = re.sub(r"^(\s*\d+)([.)])", r"\1\\\2", escaped)

    # Web addresses would become links, which ignore the escapes above.
    escaped = escaped.replace("://", "&#58;//")

    return re.sub(r"\bwww\.", "www&#46;", escaped, flags=re.IGNORECASE)


def disable_embeds(answer):
    """Keep an answer's formatting, but no images or HTML."""

    answer = re.sub(r"<(?=[A-Za-z/!?])", "&lt;", answer)

    return answer.replace("![", "!\\[")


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
                f"**{index}. {show_as_text(document['source'])}**\n"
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

def discard_upload(file_path):
    """
    Delete Gradio's copy of an indexed PDF.

    Its text is in the database, and deleting the document there should
    not leave the file behind. Files elsewhere are never touched.
    """

    try:
        path = Path(str(file_path)).resolve()
        uploads = Path(get_upload_folder()).resolve()

        if uploads in path.parents:
            path.unlink()

    except OSError as error:
        print(f"Could not remove the uploaded copy: {error}")


def remaining_files(files):
    """Keep only failed uploads selected, so they can be retried."""

    remaining = [path for path in files or [] if Path(path).is_file()]

    return gr.update(value=remaining or None, interactive=True)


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
            discard_upload(file_path)

            if result["status"] == "duplicate":

                duplicates += 1

                messages.append(
                    f"**Duplicate detected: {show_as_text(result['source'])}**\n"
                    "- This PDF is already indexed.\n"
                    "- No additional embeddings were generated."
                )

            else:

                successful += 1

                messages.append(
                    f"**Successfully processed: {show_as_text(result['source'])}**\n"
                    f"- Pages: {result['pages_processed']}\n"
                    f"- Chunks: {result['chunks_created']}\n"
                    f"- Document ID: `{result['document_id'][:16]}`"
                )

        except Exception as error:

            failed += 1

            print(f"Upload error ({filename}): {error}")

            messages.append(
                f"**Failed: {show_as_text(filename)}**\n"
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

        source = show_as_text(selected_document["source"])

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

def as_html(text):
    """
    Escape text for the HTML of a reference, which is not read as Markdown.
    """

    text = html.escape(" ".join(str(text).split()), quote=False)

    # PDF bullets often use private symbols that fonts cannot show.
    text = re.sub("[\ue000-\uf8ff]", "\u2022", text)

    # Math and image syntax are still recognised inside HTML.
    return text.replace("$", "&#36;").replace("![", "!&#91;")


def page_label(page):
    """Name the page, unless it was never recorded."""

    return "" if page is None else f", page {as_html(page)}"


def format_reference(citation):
    """One source, folded away until the reader opens it."""

    sources = citation["sources"]
    first = sources[0]
    more = f" (+{len(sources) - 1} more)" if len(sources) > 1 else ""

    lines = [
        '<details class="source">',
        f"<summary>[{citation['citation_id']}] "
        f"{as_html(first['source'])}{page_label(first['page'])}"
        f"{more}</summary>",
        f"<blockquote>{as_html(citation['excerpt'])}</blockquote>"
    ]

    # Passages sampled for an overview were not searched for.
    if citation["similarity"] is not None:
        lines.append(
            f"<p>Search match: {citation['similarity']:.0f}%. This shows "
            "how close the wording is to your question, not how reliable "
            "the passage is.</p>"
        )

    for source in sources:
        document_id = source.get("document_id")
        identifier = f" (ID {as_html(document_id[:8])})" if document_id else ""

        lines.append(
            f"<p>{as_html(source['source'])}{identifier}"
            f"{page_label(source['page'])}</p>"
        )

    lines.append("</details>")

    # A blank line would end the HTML block, so there is none.
    return "\n".join(lines)


def format_reply(result):
    """Turn a pipeline result into the chat message that is shown."""

    answer = disable_embeds(result["answer"])
    citations = result.get("citations", [])

    if not citations:
        return (
            answer + "\n\n---\n\n**Supporting References:** "
            "No relevant document passages were retrieved."
        )

    return (
        answer + "\n\n---\n\n**Supporting References**\n\n"
        + "\n".join(format_reference(citation) for citation in citations)
    )


def chat_with_documents(
    question, chat_history, on_text=None, on_check=None, document_id=None
):
    """Handle questions, conversation history and citations."""

    history = list(chat_history or [])

    if not question or not question.strip():
        return question, history, history

    question = question.strip()

    try:

        result = rag.answer(
            question,
            chat_history=history,
            on_text=on_text,
            on_check=on_check,
            **({"document_id": document_id} if document_id else {})
        )

        answer = format_reply(result)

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


def chat_stream(question, chat_history, document_id=None):
    """
    Show the question at once and the answer while it is being written.

    Yields the same three outputs as chat_with_documents(), whose result
    is the last one.
    """

    history = list(chat_history or [])

    if not question or not question.strip():
        yield question, history, history
        return

    def shown(reply):
        """The conversation with a reply that is still being written."""

        return "", history + [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": reply}
        ], history

    events = queue.Queue()

    def work():
        try:
            events.put(("done", chat_with_documents(
                question,
                history,
                on_text=lambda text: events.put(("text", text)),
                on_check=lambda: events.put(("check", None)),
                document_id=document_id
            )))
        except BaseException as error:
            events.put(("failed", error))

    yield shown("_Searching your documents…_")

    threading.Thread(target=work, daemon=True).start()
    text = ""

    while True:
        waiting = [events.get()]

        # Draw only the newest state if the model is ahead of the page.
        while not events.empty():
            waiting.append(events.get())

        for kind, value in waiting:
            if kind == "done":
                yield value
                return

            if kind == "failed":
                raise value

            if kind == "text":
                text = value

        reply = disable_embeds(text)

        if waiting[-1][0] == "check":
            reply += "\n\n_Checking this against your documents…_"

        yield shown(reply)
        time.sleep(REDRAW_SECONDS)


def clear_chat():
    """Clear the current session's conversation."""

    return "", [], []


# ============================================================
# USER INTERFACE
# ============================================================

CSS = """
/* Design tokens, mapped onto Gradio's own theme variables */
body, body.dark, .gradio-container {
    --bg: #09090B; --surface: #101114; --raised: #17181D; --elevated: #1E2026;
    --line: rgba(255,255,255,.08); --line-2: rgba(255,255,255,.14);
    --text: #F5F5F7; --text-2: #A1A1AA; --muted: #8E8E96;
    --accent: #8B9CFB; --warning: #FBBF24; --danger: #FB7185;
    --fast: 140ms; --standard: 200ms; --ease: cubic-bezier(.2,.8,.2,1);

    --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --body-background-fill: var(--bg);
    --background-fill-primary: var(--surface);
    --background-fill-secondary: var(--raised);
    --block-background-fill: var(--surface);
    --block-border-color: var(--line);
    --border-color-primary: var(--line);
    --body-text-color: var(--text);
    --body-text-color-subdued: var(--text-2);
    --block-label-text-color: var(--text-2);
    --block-title-text-color: var(--text);
    --block-info-text-color: var(--text-2);
    --input-background-fill: var(--raised);
    --input-border-color: var(--line-2);
    --input-border-color-focus: var(--accent);
    --input-placeholder-color: var(--muted);
    --button-primary-background-fill: var(--accent);
    --button-primary-background-fill-hover: #A3B1FC;
    --button-primary-text-color: var(--bg);
    --button-secondary-background-fill: var(--raised);
    --button-secondary-background-fill-hover: var(--elevated);
    --button-secondary-text-color: var(--text);
    --button-cancel-background-fill: var(--danger);
    --button-cancel-background-fill-hover: #FD8C9C;
    --button-cancel-text-color: var(--bg);
    --color-accent: var(--accent);
    --block-radius: 14px;
    --button-large-radius: 10px;
    --button-small-radius: 10px;
    color-scheme: dark;
}
body, gradio-app { background: #09090B !important; }
.gradio-container { background: #09090B !important; }
.gradio-container { box-sizing: border-box !important; width: 100% !important; min-width: 0 !important;
    max-width: 1040px !important; margin: auto !important;
    padding: 20px max(20px, env(safe-area-inset-right)) !important; }

#brand { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
#brand h1 { margin: 0; font-size: 22px; letter-spacing: -.02em; color: var(--text); }
#brand span { font-size: 14px; color: var(--text-2); }

button[role="tab"] { font-weight: 550; min-height: 44px; transition: color var(--standard); }
button[role="tab"][aria-selected="true"] { color: var(--text) !important; }
[role="tabpanel"] { animation: enter var(--standard) var(--ease); }
@keyframes enter { from { opacity: 0; } to { opacity: 1; } }

.page-title h2 { font-size: 28px; font-weight: 650; letter-spacing: -.02em; margin: 20px 0 4px; }
.page-title p { color: var(--text-2); }

.panel { background: var(--surface); border: 1px solid var(--line);
    border-radius: 14px; padding: 18px !important; overflow-wrap: anywhere; }
.steps { color: var(--text-2); }
#chat-page { max-width: 820px; margin: 0 auto; width: 100%; }

.action { min-height: 46px !important; font-weight: 600 !important; }
.action, .quiet { transition: background-color var(--fast), transform var(--fast); }
.quiet { min-height: 44px !important; }
.action:active:not(:disabled), .quiet:active:not(:disabled) { transform: scale(.98); }
button:disabled { opacity: .45; cursor: not-allowed; }
.confirm { border-left: 3px solid var(--warning); padding-left: 12px; }

.prose { line-height: 1.65; overflow-wrap: anywhere; }
.prose pre { overflow-x: auto; }
.prose table { display: block; max-width: 100%; overflow-x: auto; }
.message h2 { font-size: 18px; }
.message h3 { font-size: 15px; }
.prose blockquote { border-left: 2px solid var(--accent); padding-left: 12px; }

/* "Clear conversation" asks first, so hide the chat's own trash icon. */
#chatbot button[aria-label="Clear"] { display: none !important; }

/* Read by screen readers, not shown */
.sr-announce { position: absolute; width: 1px; height: 1px; overflow: hidden;
    clip-path: inset(50%); white-space: nowrap; }

/* Sources, folded until opened */
details.source { border: 1px solid var(--line); border-radius: 10px;
    padding: 0 12px; margin: 6px 0; font-size: 14px; }
details.source[open] { padding-bottom: 10px; }
details.source summary { cursor: pointer; padding: 11px 0; color: var(--text-2); }
.cite { color: var(--accent); cursor: pointer; white-space: nowrap; }
.cite:hover { text-decoration: underline; }
.cite:focus-visible, details.source summary:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px; }

:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }
footer { display: none !important; }

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation-duration: .01ms !important; }
    .action:active, .quiet:active { transform: none !important; }
}
"""

# Added through `head` because Gradio rewrites selectors inside `css` media
# queries, which stops rules aimed at the outer container from matching.
# Second line of defence: the browser itself refuses remote images.
IMAGE_POLICY = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="img-src \'self\' data: blob:; media-src \'self\' data: blob:">'
)

MOBILE_CSS = """<style>
@media (max-width: 640px) {
    body .gradio-container { padding: 10px !important; }
    body .gradio-container main { padding-left: 0 !important; padding-right: 0 !important; }
    body .page-title h2 { font-size: 23px; }
    body .tab-container button { padding: 0 7px !important; font-size: 14px !important; }
    body textarea, body input { font-size: 16px !important; } /* stops iOS zoom on focus */
}
</style>"""

THEME = gr.themes.Base(
    primary_hue="indigo",
    neutral_hue="zinc",
    font_mono=["SF Mono", "Menlo", "Consolas", "monospace"],
)

STARTERS = [
    "Summarize the key points.",
    "Explain the main concept in simple terms.",
    "What are the important techniques?",
]


def search_choices():
    """The choices for where a question should be answered from."""

    return [("All documents", "")] + get_document_choices()


def chat_empty_state():
    """Offer starter questions only when there is something to ask about."""

    indexed = bool(get_document_choices())

    return (
        gr.update(visible=indexed),
        gr.update(visible=not indexed),
        # A chosen document may just have been deleted.
        gr.update(choices=search_choices(), value="", visible=indexed)
    )


def title(heading, text):
    gr.Markdown(f"## {heading}\n\n{text}", elem_classes="page-title")


def lock(count):
    """Disable `count` controls while a task runs."""
    return lambda: [gr.update(interactive=False) for _ in range(count)]


def unlock(count):
    return lambda: [gr.update(interactive=True) for _ in range(count)]


def has_files(selected):
    return gr.update(interactive=bool(selected))


def ask_delete(doc):
    if not doc:
        return gr.update(visible=False), "Select a document first."
    labels = {value: label for label, value in get_document_choices()}
    name = str(labels.get(doc, doc)).replace("`", "'")
    return gr.update(visible=True), f"Delete `{name}`? Check the name before confirming."


def reset_delete():
    return gr.update(visible=False), ""


# Keeps the newest question at the top of the chat, so that it and its
# answer are in view. Stops as soon as the reader scrolls.
PAGE_SCRIPT = """() => {
    document.body.classList.add('dark');

    let asked = 0;
    let follow = false;

    const stop = (event) => {
        if (event.target.closest?.('#chatbot')) follow = false;
    };
    for (const type of ['wheel', 'touchstart', 'mousedown', 'keydown']) {
        document.addEventListener(type, stop, {passive: true});
    }

    const pin = () => {
        const box = document.querySelector('#chatbot .bubble-wrap');
        const questions = box?.querySelectorAll('.message-row.user-row');

        // Counts from zero again after the conversation is cleared.
        const count = questions?.length ?? 0;
        if (count > asked) follow = true;
        asked = count;
        if (!follow || !count) return;

        const gap = questions[asked - 1].getBoundingClientRect().top
            - box.getBoundingClientRect().top - 8;
        if (Math.abs(gap) > 1) box.scrollTop += gap;
    };

    // The chat also scrolls itself, at no fixed time after drawing, so
    // pin after every change and after every scroll that was not the reader's.
    new MutationObserver(() => setTimeout(pin, 30)).observe(
        document.body, {subtree: true, childList: true, characterData: true}
    );
    document.addEventListener('scroll', () => setTimeout(pin, 30), true);

    // Make [C1] in an answer open the passage it refers to. This is done
    // here so that the stored conversation stays plain text.
    const linkCitations = () => {
        for (const reply of document.querySelectorAll('#chatbot .bot-row')) {
            const walker = document.createTreeWalker(reply, NodeFilter.SHOW_TEXT);
            const texts = [];
            while (walker.nextNode()) {
                const node = walker.currentNode;
                if (/\\[C\\d+\\]/.test(node.data) && !node.parentElement.closest(
                        '.cite, details, code, pre, a')) {
                    texts.push(node);
                }
            }
            if (!reply.querySelector('details.source')) continue;

            for (const node of texts) {
                const parts = node.data.split(/(\\[C\\d+\\])/);
                node.replaceWith(...parts.map((part, index) => {
                    if (index % 2 === 0) return document.createTextNode(part);
                    const link = document.createElement('span');
                    link.className = 'cite';
                    link.role = 'button';
                    link.tabIndex = 0;
                    link.title = 'Show this source';
                    link.setAttribute('aria-label', 'Show source ' + part.slice(1, -1));
                    link.textContent = part;
                    return link;
                }));
            }
        }
    };

    const openSource = (event) => {
        const link = event.target.closest?.('.cite');
        if (!link) return;
        if (event.type === 'keydown' && !['Enter', ' '].includes(event.key)) return;
        event.preventDefault();
        event.stopPropagation();
        follow = false;

        const source = [...link.closest('.bot-row').querySelectorAll('details.source')]
            .find((item) => item.querySelector('summary').textContent.trim()
                .startsWith(link.textContent));
        if (!source) return;
        source.open = true;

        // Below the chat's own label, which covers its first line.
        const box = link.closest('.bubble-wrap');
        box.scrollTop += source.getBoundingClientRect().top
            - box.getBoundingClientRect().top - 44;
        source.querySelector('summary').focus({preventScroll: true});
    };
    document.addEventListener('click', openSource, true);
    document.addEventListener('keydown', openSource, true);

    // Copy an answer as readable text, not as the HTML of its references.
    document.addEventListener('click', (event) => {
        const button = event.target.closest?.('button[aria-label="Copy message"]');
        // The buttons sit in a strip that follows the message.
        const reply = button?.closest('.message-buttons')
            ?.previousElementSibling?.querySelector('.prose');
        if (!reply?.querySelector('details.source')) return;

        const answer = [];
        for (const part of reply.children) {
            if (part.tagName === 'HR') break;
            answer.push(part.innerText.trim());
        }
        const sources = [...reply.querySelectorAll('details.source summary')]
            .map((item) => item.textContent.trim());
        const text = [...answer, ['Sources:', ...sources].join('\\n')].join('\\n\\n');

        // After the chat's own copy, so that this one is what remains.
        setTimeout(() => navigator.clipboard.writeText(text), 100);
    }, true);

    // Screen readers. The chat would be read again on every update while
    // an answer is written, so it is silenced and the finished answer is
    // announced once instead.
    const announcer = document.createElement('div');
    announcer.className = 'sr-announce';
    announcer.role = 'status';
    document.body.append(announcer);
    let announced = '';
    let returnFocus = false;

    // Whoever sends with a mouse or keyboard gets the question box back.
    // Not on touch screens, where that would open the on-screen keyboard.
    const remember = (event) => {
        const sent = event.type === 'click'
            ? event.target.closest?.('button')?.textContent.trim() === 'Send'
            : event.key === 'Enter' && !event.shiftKey
                && event.target.matches?.('textarea');
        if (sent) returnFocus = matchMedia('(pointer: fine)').matches;
    };
    document.addEventListener('click', remember, true);
    document.addEventListener('keydown', remember, true);

    const describeChat = () => {
        document.querySelector('#chatbot [role="log"]')
            ?.setAttribute('aria-live', 'off');
        // Gradio 6 can announce an untranslated key such as "common.complete".
        for (const status of document.querySelectorAll('.sr-only[role="status"]')) {
            const node = status.firstChild;
            if (node?.data?.trim().startsWith('common.')) node.data = '';
        }
        for (const panel of document.querySelectorAll('.announce, .confirm')) {
            panel.setAttribute('role', 'status');
        }

        const rows = document.querySelectorAll('#chatbot .message-row');
        const reply = rows.length
            ? rows[rows.length - 1].querySelector('.prose') : null;
        const text = reply?.textContent || '';
        if (!rows.length) announced = '';
        if (!/Supporting References|Unable to process your question/.test(text)) return;

        const answer = [];
        for (const part of reply.children) {
            if (part.tagName === 'HR') break;
            answer.push(part.innerText.trim());
        }
        const spoken = answer.join(' ').replace(/\\s*\\[C\\d+\\]/g, '');
        const key = rows.length + spoken;
        if (key === announced) return;
        announced = key;
        announcer.textContent = 'Answer: ' + spoken;

        // The box is unlocked shortly after the answer arrives.
        if (returnFocus) {
            returnFocus = false;
            setTimeout(() => {
                if (document.activeElement === document.body) {
                    document.querySelector('textarea[placeholder^="Ask"]')
                        ?.focus({preventScroll: true});
                }
            }, 700);
        }
    };
    new MutationObserver(() => setTimeout(describeChat, 100)).observe(
        document.body, {subtree: true, childList: true, characterData: true}
    );

    // When a confirmation appears, move to its safe choice, and go back to
    // where the reader was once it closes.
    const asked_from = new Map();
    const followConfirmations = () => {
        for (const button of document.querySelectorAll('button.safe')) {
            if (button.offsetParent !== null && !asked_from.has(button)) {
                asked_from.set(button, document.activeElement);
                button.focus();
            }
        }
        // A closed confirmation is removed from the page, not just hidden.
        for (const [button, origin] of asked_from) {
            if (button.isConnected && button.offsetParent !== null) continue;
            asked_from.delete(button);
            // The button that asked may still be locked.
            setTimeout(() => {
                if (document.activeElement === document.body) origin?.focus();
            }, 700);
        }
    };
    new MutationObserver(() => setTimeout(followConfirmations, 60)).observe(
        document.body, {subtree: true, childList: true, attributes: true,
                        attributeFilter: ['class', 'style']}
    );

    new MutationObserver(() => setTimeout(linkCitations, 30)).observe(
        document.body, {subtree: true, childList: true, characterData: true}
    );
}"""


with gr.Blocks(
    title="SolveAI - Local Document Assistant",
    analytics_enabled=False,
    # Remove abandoned uploads after a day.
    delete_cache=(3600, 86400),
) as demo:

    gr.HTML('<div id="brand"><h1>SolveAI</h1>'
            '<span>Local PDF assistant</span></div>')

    history = gr.State(value=[])

    with gr.Tabs() as tabs:

        with gr.Tab("Dashboard", id="home"):
            title("Your knowledge base",
                  "Add PDFs, then ask questions about them.")
            home_status = gr.Markdown(elem_classes="panel")
            with gr.Row():
                go_upload = gr.Button("Upload documents", variant="primary",
                                      elem_classes="action")
                go_chat = gr.Button("Open chat", elem_classes="action")
            gr.Markdown("1. Upload one or more PDFs.\n"
                        "2. Wait for processing to finish.\n"
                        "3. Ask a question in Chat.", elem_classes="steps")
            gr.Markdown("Powered by Ollama, Qwen 2.5 3B and ChromaDB.",
                        elem_classes="steps")

        with gr.Tab("Chat", id="chat"):
            with gr.Column(elem_id="chat-page"):
                title("Chat with your documents",
                      "Answers include supporting references when found.")
                chatbot = gr.Chatbot(
                    elem_id="chatbot",
                    label="Conversation",
                    height="55dvh",
                    buttons=["copy"],
                    # The page script decides where the chat scrolls to.
                    autoscroll=False,
                    allow_tags=False,
                    placeholder="### What would you like to know?\n"
                                "Upload a PDF first, then ask below or pick a starter.",
                )
                scope = gr.Dropdown(
                    label="Search in",
                    choices=search_choices(),
                    value="",
                    interactive=True,
                    elem_id="scope",
                )
                no_documents = gr.Markdown(
                    "No documents yet. Add a PDF on the Upload tab to "
                    "start asking questions.",
                    elem_classes="panel",
                    visible=False,
                )
                with gr.Row() as starter_row:
                    starters = [gr.Button(text, size="sm", elem_classes="quiet")
                                for text in STARTERS]
                with gr.Row(equal_height=True):
                    question = gr.Textbox(
                        label="Your question",
                        show_label=False,
                        placeholder="Ask about your PDFs...",
                        lines=1,
                        max_lines=5,
                        scale=6,
                    )
                    send = gr.Button("Send", variant="primary", scale=1,
                                     elem_classes="action")
                clear = gr.Button("Clear conversation", size="sm",
                                  elem_classes="quiet")
                with gr.Row(visible=False) as clear_row:
                    keep_chat = gr.Button("Keep conversation",
                                          elem_classes=["action", "safe"])
                    confirm_clear = gr.Button("Yes, clear it", variant="stop",
                                              elem_classes="action")

        with gr.Tab("Upload", id="upload"):
            title("Upload documents",
                  "PDF only. Exact duplicates are skipped.")
            files = gr.File(
                label="Drop PDF files here",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath",
                height=220,
            )
            process = gr.Button("Process and index", variant="primary",
                                interactive=False, elem_classes="action")
            upload_result = gr.Markdown("No files processed yet.",
                                        elem_classes=["panel", "announce"])
            upload_status = gr.Markdown(elem_classes="panel")
            with gr.Accordion("Indexed documents", open=False):
                upload_list = gr.Markdown()

        with gr.Tab("Manage", id="manage"):
            title("Manage documents", "Review or remove indexed PDFs.")
            manage_status = gr.Markdown(elem_classes="panel")
            manage_list = gr.Markdown(elem_classes="panel")
            refresh = gr.Button("Refresh list", elem_classes="action")
            dropdown = gr.Dropdown(
                label="Document to delete",
                choices=get_document_choices(),
                interactive=True,
                value=None,
            )
            delete = gr.Button("Delete document", variant="stop",
                               elem_classes="action")
            delete_result = gr.Markdown(elem_classes="confirm")
            with gr.Row(visible=False) as confirm_row:
                cancel = gr.Button("Keep document",
                                   elem_classes=["action", "safe"])
                confirm = gr.Button("Yes, delete document",
                                    variant="stop", elem_classes="action")

    # ---------------- Events ----------------

    go_upload.click(lambda: gr.Tabs(selected="upload"), outputs=tabs)
    go_chat.click(lambda: gr.Tabs(selected="chat"), outputs=tabs)

    for button, text in zip(starters, STARTERS):
        button.click(lambda value=text: value, outputs=question)

    # Lock chat controls so a question can't be sent twice or cleared mid-answer.
    # .then() runs even after an error, so controls are always unlocked.
    chat_controls = [question, send, clear, scope, *starters]
    for trigger in (send.click, question.submit):
        trigger(
            lock(len(chat_controls)), outputs=chat_controls, queue=False,
        ).then(
            chat_stream,
            inputs=[question, history, scope],
            outputs=[question, chatbot, history],
            # The chat itself shows what is happening.
            show_progress="hidden",
        ).then(unlock(len(chat_controls)), outputs=chat_controls)

    clear.click(lambda: gr.update(visible=True), outputs=clear_row)
    keep_chat.click(lambda: gr.update(visible=False), outputs=clear_row)
    confirm_clear.click(
        clear_chat, outputs=[question, chatbot, history]
    ).then(lambda: gr.update(visible=False), outputs=clear_row)

    files.change(has_files, inputs=files, outputs=process)

    process.click(lock(2), outputs=[process, files]).then(
        process_documents,
        inputs=[files],
        outputs=[upload_result, upload_status, upload_list, dropdown],
    ).then(
        refresh_all_documents,
        outputs=[upload_status, upload_list, manage_list,
                 manage_status, dropdown],
    ).then(get_database_status, outputs=home_status
    ).then(chat_empty_state, outputs=[starter_row, no_documents, scope]
    ).then(remaining_files, inputs=files, outputs=files
    ).then(has_files, inputs=files, outputs=process)

    refresh.click(
        refresh_documents,
        outputs=[manage_list, manage_status, dropdown],
    ).then(get_database_status, outputs=home_status
    ).then(chat_empty_state, outputs=[starter_row, no_documents, scope])

    delete.click(ask_delete, inputs=dropdown,
                 outputs=[confirm_row, delete_result])
    cancel.click(reset_delete, outputs=[confirm_row, delete_result])
    dropdown.input(reset_delete, outputs=[confirm_row, delete_result])

    delete_controls = [confirm, cancel, delete, dropdown, refresh]
    confirm.click(lock(5), outputs=delete_controls).then(
        delete_and_refresh,
        inputs=[dropdown],
        outputs=[delete_result, manage_list, manage_status,
                 dropdown, upload_status, upload_list],
    ).then(get_database_status, outputs=home_status
    ).then(unlock(5), outputs=delete_controls
    ).then(chat_empty_state, outputs=[starter_row, no_documents, scope]
    ).then(lambda: gr.update(visible=False), outputs=confirm_row)

    demo.load(
        refresh_all_documents,
        outputs=[upload_status, upload_list, manage_list,
                 manage_status, dropdown],
    ).then(get_database_status, outputs=home_status
    ).then(chat_empty_state, outputs=[starter_row, no_documents, scope])


# Settings of the page that Gradio takes when the server starts.
LAUNCH_OPTIONS = {
    "theme": THEME,
    "css": CSS,
    "head": IMAGE_POLICY + MOBILE_CSS,
    "js": PAGE_SCRIPT,
    "max_file_size": f"{MAX_PDF_SIZE_MB}mb",
    # Gradio would otherwise keep every question and answer in the browser.
    "run_history": False,
    "footer_links": ["api", "gradio"],
    # Extra servers and install features that SolveAI does not use.
    "ssr_mode": False,
    "mcp_server": False,
    "pwa": False,
}


if __name__ == "__main__":
    # In the background, so the page opens at once.
    threading.Thread(target=rag.warm_up, daemon=True).start()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        **LAUNCH_OPTIONS,
    )
