"""
news_client.py

Adapted from Tiago Valverde's APIJSONExtractService:
https://www.tiagovalverde.com/posts/building-a-basic-etl-pipeline-in-python-with-oop

Pagination added after the audit confirmed the original single-page fetch was
the dominant bottleneck for high-volume entities (e.g. Apple: totalResults
19,400, only 49 fetched). This is bounded, not exhaustive -- see
NEWSAPI_MAX_PAGES below. Query semantics (the quoted-phrase q) are
deliberately unchanged, per instruction, to isolate the effect of pagination
before touching relevance semantics.
"""
import os
from abc import ABC, abstractmethod

import pandas as pd
import requests

NEWSAPI_BASE_URL = "https://newsapi.org/v2/everything"

DEFAULT_PAGE_SIZE = int(os.getenv("NEWSAPI_PAGE_SIZE", 50))
# NewsAPI's free Developer plan does not allow paging arbitrarily deep
# regardless of totalResults -- it returns an error once you go past what
# the plan permits. 2 pages (100 articles at the default page size) is a
# deliberately conservative default; MAX_PAGES is the hard ceiling on API
# calls per entity per refresh, independent of how large totalResults is.
DEFAULT_MAX_PAGES = int(os.getenv("NEWSAPI_MAX_PAGES", 2))


class ExtractService(ABC):
    @abstractmethod
    def extract(self):
        pass


class NewsAPIExtractService(ExtractService):
    """Pulls recent articles mentioning `entity` from NewsAPI's /v2/everything endpoint."""

    def __init__(self, entity: str, api_key: str, from_date: str = None,
                 page_size: int = None, max_pages: int = None):
        self.entity = entity
        self.api_key = api_key
        self.from_date = from_date
        self.page_size = page_size or DEFAULT_PAGE_SIZE
        self.max_pages = max_pages or DEFAULT_MAX_PAGES
        # Populated by extract() -- what audit_funnel.py and refresh() logging
        # read to report totalResults / pages fetched / raw articles fetched,
        # without a second, duplicate network call to re-derive them.
        self.last_fetch_stats = {}

    def _fetch_page(self, page_num: int) -> dict:
        params = {
            "q": f'"{self.entity}"',
            "sortBy": "publishedAt",
            "language": "en",
            "pageSize": self.page_size,
            "page": page_num,
            "apiKey": self.api_key,
        }
        if self.from_date:
            params["from"] = self.from_date

        response = requests.get(NEWSAPI_BASE_URL, params=params, timeout=15)

        # NewsAPI returns HTTP 426 (and a JSON error body) if a request goes
        # past what the current plan allows to page into -- treat that as
        # "no more pages available", not a hard failure, so one entity's
        # plan limit doesn't take down the whole refresh.
        if response.status_code == 426:
            return {"status": "error", "code": "upgradeRequired", "articles": [], "totalResults": 0}

        response.raise_for_status()
        payload = response.json()
        if payload.get("status") == "error":
            return payload
        return payload

    def extract(self) -> pd.DataFrame:
        all_articles = []
        total_results = None

        for page_num in range(1, self.max_pages + 1):
            payload = self._fetch_page(page_num)

            if total_results is None:
                total_results = payload.get("totalResults", 0) or 0

            page_articles = payload.get("articles", [])
            all_articles.extend(page_articles)

            if payload.get("status") == "error":
                break  # plan limit or other API-side stop -- keep what we have
            if not page_articles:
                break  # NewsAPI returned nothing at all -- genuinely no more results
            if len(all_articles) >= total_results:
                break  # already have everything NewsAPI reports existing
            # Deliberately NOT stopping just because this page returned fewer
            # than page_size. Confirmed real bug: Apple reported
            # totalResults=19,105 but page 1 returned only 49/50 articles --
            # NewsAPI can hand back a page slightly short of the requested
            # size even when far from exhausted (likely post-count filtering
            # of duplicate/removed articles). That heuristic caused a
            # confirmed premature stop after a single page for every
            # high-volume entity, which is the whole bug being fixed here.

        self.last_fetch_stats = {
            "totalResults": total_results,
            "pages_fetched": min(page_num, self.max_pages),
            "raw_articles_fetched": len(all_articles),
        }
        print(f"[news_client] {self.entity!r}: totalResults={total_results}, "
              f"pages_fetched={self.last_fetch_stats['pages_fetched']}, "
              f"raw_articles_fetched={len(all_articles)}")

        cols = ["title", "source", "url", "publishedAt", "description", "entity"]
        if not all_articles:
            return pd.DataFrame(columns=cols)

        data = pd.DataFrame(all_articles)
        # NewsAPI's "source" field is a nested dict {"id": ..., "name": ...} -> flatten to name
        data["source"] = data["source"].apply(lambda s: s.get("name") if isinstance(s, dict) else s)
        data["entity"] = self.entity

        return data[[c for c in cols if c in data.columns]]


if __name__ == "__main__":
    # Quick manual smoke test: python news_client.py
    from dotenv import load_dotenv

    load_dotenv()
    key = os.getenv("NEWSAPI_KEY")
    if not key:
        print("Set NEWSAPI_KEY in .env first.")
    else:
        extractor = NewsAPIExtractService(entity="Tesla", api_key=key)
        df = extractor.extract()
        print(df.head())
        print(f"\n{len(df)} rows fetched; stats: {extractor.last_fetch_stats}")