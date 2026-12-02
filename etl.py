"""
etl.py

Adapted from Tiago Valverde's BasicTransformService + ETLPipeline:
https://www.tiagovalverde.com/posts/building-a-basic-etl-pipeline-in-python-with-oop

Phase 2 additions:
  - refresh_company_sources(): fetch official RSS/Atom feeds for entities
    that have a feed_url configured (via database.set_feed_url), tag the
    rows source_type='company', is_relevant=1 by definition. No LLM or
    relevance classification needed -- a company's own press release IS
    about the company.
"""
from abc import ABC, abstractmethod

import pandas as pd

from database import SQLiteLoadService, resolve_entity_casing, normalize_entity_key, get_feed_url
from news_client import NewsAPIExtractService
from relevance import filter_relevant


class TransformService(ABC):
    @abstractmethod
    def transform(self, data):
        pass


class BasicTransformService(TransformService):
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if data.empty:
            return data
        data = data.drop_duplicates(subset="url")
        data = data.ffill()
        data = data.dropna(subset=["title", "publishedAt"])

        # Entity-relevance filter. Sets is_relevant (1 / 2 / NaN deferred).
        if not data.empty:
            entity = data["entity"].iloc[0]
            data = filter_relevant(entity, data)

        # Explicit source_type on every news row so the schema is
        # consistent from the first insert (not relying on DB default).
        if not data.empty:
            data = data.copy()
            data["source_type"] = "news"

        return data


class ETLPipeline:
    def __init__(self, extractor, transformer, loader):
        self.extractor = extractor
        self.transformer = transformer
        self.loader = loader

    def run(self) -> int:
        extracted_data = self.extractor.extract()
        transformed_data = self.transformer.transform(extracted_data)
        return self.loader.load(transformed_data)


def refresh(entities: list, api_key: str) -> dict:
    """Run the news ETL pipeline once per tracked entity. Returns
    {entity: rows_loaded_or_error}."""
    results = {}
    for entity in entities:
        canonical_entity = resolve_entity_casing(entity)
        pipeline = ETLPipeline(
            extractor=NewsAPIExtractService(entity=canonical_entity, api_key=api_key),
            transformer=BasicTransformService(),
            loader=SQLiteLoadService(),
        )
        try:
            results[canonical_entity] = pipeline.run()
        except Exception as e:
            results[canonical_entity] = f"error: {e}"
    return results


def refresh_company_sources(entities: list) -> dict:
    """
    Fetch and store official company-source articles for the given entities.

    Uses feed_url from entity_profiles. Entities without a configured
    feed_url are skipped with a clear note (call database.set_feed_url
    first). No LLM or relevance classifier runs on these rows: a company's
    own feed is by definition PRIMARY for that company.

    Returns {entity: rows_loaded_or_status_message}.
    """
    from sources.rss_client import RSSExtractService

    results = {}
    loader = SQLiteLoadService()

    for entity in entities:
        canonical = resolve_entity_casing(entity)
        feed_url = get_feed_url(canonical)

        if not feed_url:
            results[canonical] = "no feed_url configured (call database.set_feed_url first)"
            continue

        try:
            df = RSSExtractService(entity=canonical, feed_url=feed_url).extract()
            if df.empty:
                results[canonical] = 0
                continue

            df = df.copy()
            df["is_relevant"] = 1        # by definition: it is the company's own feed
            df["source_type"] = "company"

            n = loader.load(df)
            results[canonical] = n
        except Exception as e:
            results[canonical] = f"error: {e}"

    return results


if __name__ == "__main__":
    # Quick smoke test: python etl.py
    import os
    from dotenv import load_dotenv

    load_dotenv()
    key = os.getenv("NEWSAPI_KEY")
    if not key:
        print("Set NEWSAPI_KEY in .env first.")
    else:
        print(refresh(["Tesla", "Rivian"], api_key=key))