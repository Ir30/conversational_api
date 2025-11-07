from typing import List, Any, Optional
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document


class EnsembleRetriever(BaseRetriever):
    """Ensemble of retrievers."""

    retrievers: List[BaseRetriever]
    weights: Optional[List[float]] = None
    c: Optional[int] = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Get relevant documents from all retrievers."""
        # Get results from all retrievers
        results = []
        for retriever in self.retrievers:
            docs = retriever.get_relevant_documents(query)
            results.extend(docs)
        return results[:self.c] if self.c else results

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Get relevant documents from all retrievers asynchronously."""
        import asyncio

        # Get results from all retrievers
        tasks = [retriever.aget_relevant_documents(query) for retriever in self.retrievers]
        results = []
        for docs in await asyncio.gather(*tasks):
            results.extend(docs)
        return results[:self.c] if self.c else results