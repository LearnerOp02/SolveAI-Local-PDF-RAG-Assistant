import chromadb

from config import CHROMA_PATH, COLLECTION_NAME
class VectorStore:
    """
    Manages document embeddings and metadata
    using persistent ChromaDB storage.
    """

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks, embeddings, metadatas, ids):
        """Store document chunks, embeddings and metadata."""

        if not (
            len(chunks) == len(embeddings)
            == len(metadatas) == len(ids)
        ):
            raise ValueError(
                "All input lists must have the same length."
            )

        if not chunks:
            return

        if len(set(ids)) != len(ids):
            raise ValueError("Document IDs must be unique.")

        # ChromaDB limits how much one write may hold.
        size = self.client.get_max_batch_size()
        stored = 0

        try:
            for start in range(0, len(ids), size):
                end = start + size
                self.collection.upsert(
                    ids=ids[start:end],
                    documents=chunks[start:end],
                    embeddings=embeddings[start:end],
                    metadatas=metadatas[start:end]
                )
                stored = min(end, len(ids))

        except Exception:
            # A partly stored document would count as already indexed.
            for start in range(0, stored, size):
                self.collection.delete(
                    ids=ids[start:min(start + size, stored)]
                )

            raise

        print(f"Successfully stored {len(chunks)} chunks.")

    @staticmethod
    def _only(document_id):
        """Return a filter for one document, or nothing for all of them."""

        if not document_id:
            return {}

        # Documents indexed by early versions are known by their name.
        if document_id.startswith("legacy:"):
            return {"where": {"source": document_id[len("legacy:"):]}}

        return {"where": {"document_id": document_id}}

    def search(self, query_embedding, top_k=4, document_id=None):
        """Find the most relevant document chunks."""

        if not query_embedding:
            raise ValueError("Query embedding cannot be empty.")

        total_chunks = self.collection.count()

        if total_chunks == 0:
            return []

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_chunks),
            include=["documents", "metadatas", "distances"],
            **self._only(document_id)
        )

    def all_chunks(self, document_id=None):
        """Return stored chunks as (text, metadata) pairs."""

        results = self.collection.get(
            include=["documents", "metadatas"],
            **self._only(document_id)
        )

        return [
            (text, metadata)
            for text, metadata in zip(
                results["documents"], results["metadatas"]
            )
            if text and metadata and metadata.get("source")
        ]

    def count_documents(self):
        """Return the total number of stored chunks."""

        return self.collection.count()

    def list_documents(self):
        """List indexed PDFs with their page and chunk counts."""

        results = self.collection.get(
            include=["metadatas"]
        )

        documents = {}

        for metadata in results["metadatas"]:
            if not metadata:
                continue

            source = metadata.get("source")

            if not source:
                continue

            # Support documents indexed before Step 13.2
            document_id = metadata.get(
                "document_id",
                f"legacy:{source}"
            )

            if document_id not in documents:
                documents[document_id] = {
                    "document_id": document_id,
                    "source": source,
                    "pages": set(),
                    "chunks": 0
                }

            documents[document_id]["pages"].add(
                metadata.get("page")
            )

            documents[document_id]["chunks"] += 1

        document_list = []

        for document in documents.values():
            document_list.append({
                "document_id": document["document_id"],
                "source": document["source"],
                "pages": len(document["pages"] - {None}),
                "chunks": document["chunks"]
            })

        return sorted(
            document_list,
            key=lambda item: (
                item["source"].lower(),
                item["document_id"]
            )
        )

    def document_exists(self, document_id):
        """Check whether a document ID is already indexed."""

        results = self.collection.get(
            where={"document_id": document_id},
            include=[]
        )

        return len(results["ids"]) > 0

    def delete_by_document_id(self, document_id):
        """
        Delete only the selected document.

        Supports both new document IDs and legacy records.
        """

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        if document_id.startswith("legacy:"):
            source = document_id[len("legacy:"):]

            existing = self.collection.get(
                where={"source": source},
                include=[]
            )

            deleted_count = len(existing["ids"])

            if deleted_count:
                self.collection.delete(
                    where={"source": source}
                )

            return deleted_count

        existing = self.collection.get(
            where={"document_id": document_id},
            include=[]
        )

        deleted_count = len(existing["ids"])

        if deleted_count:
            self.collection.delete(
                where={"document_id": document_id}
            )

        return deleted_count
