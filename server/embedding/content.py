"""The content namespaces' embedder under the Postgres authority (design §2.3, §5.4).

By default it is the served embedder's vectors cut to the content model's prefix
(`settings.content_model()`), so a content vector of record is 1,024 dims while memories
keep the served width. With `content_embedding_provider` `compatible` it is the
OpenAI-compatible endpoint at `content_embedding_base_url`, such as the chart's regional
embedder, serving `content_embedding_model` at its native 1,024 dims through the same
client as any compatible endpoint, with the same per-org cache.

A search over memories and documents embeds its query for both (`query_vectors`): with the
prefix, one embed whose full vector reads memories and whose prefix reads documents; with an
endpoint, one embed for each, sent at once.
"""

from __future__ import annotations

import asyncio

from server.core.provider_keys import content_embedding_key
from server.core.vectors.prefix import CONTENT_DIMS
from server.embedding.compatible import CompatibleEmbedder
from server.embedding.embedder import get_embedder
from server.embedding.prefix import PrefixEmbedder
from server.settings import settings


def content_embedder() -> PrefixEmbedder | CompatibleEmbedder:
    """The embedder of content namespaces' chunks and queries. ValueError when the
    content settings name no model this process can embed with (`settings.content_model()`),
    or the endpoint's URL is not an HTTP(S) root without credentials."""
    model = settings.content_model()
    if settings.content_embedding_provider == "compatible":
        return CompatibleEmbedder(
            model=model,
            dim=CONTENT_DIMS,
            base_url=settings.content_embedding_base_url,
            api_key=content_embedding_key(),
        )
    return PrefixEmbedder(base=get_embedder(), spec=model)


async def query_vectors(text: str) -> tuple[list[float], list[float]]:
    """A query's vector for memories and its vector for documents. With the prefix, one
    embed by the served embedder and its renormalised prefix. With an endpoint, the
    served embedder's and the endpoint's embeds at once: each provider client counts its
    wait as provider time (`request_work.provider_wait`), overlapping waits once."""
    embedder = content_embedder()
    if isinstance(embedder, PrefixEmbedder):
        full = await embedder.base.embed(text)
        return full, embedder.project(full)
    memories, documents = await asyncio.gather(get_embedder().embed(text), embedder.embed(text))
    return memories, documents
