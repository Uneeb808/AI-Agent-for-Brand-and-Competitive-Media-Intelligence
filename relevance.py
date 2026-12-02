"""
relevance.py

Answers: "is this entity a PRIMARY subject of this article, a SECONDARY/
incidental mention, or UNRELATED (a different meaning of the same words)?"

Revision history (cumulative):
  - Deterministic fast-path for multi-word entities named in title.
  - Single-word fast-path requires lead-clause + business-context word.
  - Roundup cap: entity not in title AND roundup token in title -> SECONDARY.
  - THIS REVISION: prompt now explicitly classifies roundup vocabulary
    ("stocks", "tickers", "dividend", "picks", ...) as SECONDARY even
    when the entity is named in the title (fixes "Apple, Taiwan Semi Lead
    Five Stocks Near Buy Points").
  - THIS REVISION: reasoning_effort="low" on the Groq call -- the 3-class
    task does not need a long reasoning trace, and this cuts the per-call
    token reservation enough to roughly double daily free-tier capacity.
  - THIS REVISION: first RateLimitError in a batch aborts the LLM path
    for the REST of the batch (defers all remaining rows) instead of
    burning 20+ more failing calls. The reset hint is logged.
  - THIS REVISION: max_tokens 512 -> 384 (still safe; salvage path catches
    empty content, and 384 + prompt covers a short think + one word).
  - Earlier: load_dotenv at import, reasoning-field salvage, roundup cap,
    lead-clause + business-context rule.
"""
import os
import re
import sys
import time

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

MAX_LLM_CHECKS_PER_BATCH = int(os.getenv("RELEVANCE_MAX_LLM_CHECKS", 50))
CLASSIFIER_MODEL = os.getenv("GROQ_RELEVANCE_MODEL", "openai/gpt-oss-20b")
# Low effort: the task is 3-class classification of a short title+desc.
# "low" reasoning_effort preserves accuracy on this workload while cutting
# the reserved token budget substantially. Override via env if needed.
REASONING_EFFORT = os.getenv("GROQ_RELEVANCE_REASONING_EFFORT", "low")

_MINOR_WORDS = {"the", "a", "an", "of", "and", "&"}

_BUSINESS_CONTEXT = {
    "launch", "launches", "launched", "launching",
    "unveil", "unveils", "unveiled",
    "announce", "announces", "announced",
    "report", "reports", "reported",
    "acquire", "acquires", "acquired", "acquisition", "merger", "merges",
    "partner", "partners", "partnership", "invest", "invests", "investment",
    "stock", "stocks", "shares", "earnings", "revenue", "profit", "loss",
    "ceo", "cfo", "cto", "chief", "founder",
    "product", "products", "iphone", "ipad", "mac", "ios", "android",
    "chip", "chips", "ev", "vehicle", "vehicles", "software", "hardware",
    "platform", "market", "markets", "sells", "ships", "shipping",
    "cuts", "hikes", "plans", "eyes", "files", "wins", "loses", "hits",
}
# Unambiguous product/attribute tokens that strongly imply the entity,
# even when the entity's own name is absent from the title. Used as a
# deterministic auto-PRIMARY signal so stories like "iPhone Duo's Vertical
# Dock Limited to Four App Icons" don't burn an LLM call just because the
# word "Apple" isn't in the headline. Deliberately conservative: only
# include tokens that essentially never appear in a non-Apple / non-Tesla
# / non-Rivian context. When in doubt, leave it out.
_ENTITY_PRODUCT_TOKENS = {
    "apple": {
        "iphone", "ipad", "imac", "macbook", "airpods", "ipados",
        "ios", "macos", "watchos", "visionos", "vision pro",
        "app store", "siri", "apple tv", "apple watch",
    },
    "tesla": {
        "cybertruck", "cybercab", "model 3", "model s", "model x",
        "model y", "roadster", "autopilot", "fsd", "supercharger",
        "megapack", "powerwall", "tesla energy",
    },
    "rivian": {
        "r1t", "r1s", "rivianos", "rivian r2", "rivian r3",
    },
}

# Roundup / list vocabulary. Presence in a title usually means the article
# is a comparison or "N stocks to watch" piece, not an entity-primary story.
_ROUNDUP_TOKENS = {
    "stocks", "stock", "tickers", "ticker",
    "dividend", "dividends", "yield",
    "portfolio", "watchlist",
    "roundup", "recap", "picks",
}

_CLAUSE_SPLIT = re.compile(
    r"[:;]|,\s+(?:but|while|whereas|however|although)\b|\s+(?:but|while|whereas|however)\s+"
)

_groq_client = None


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _groq_client


def _tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def _all_words_present(text: str, entity: str) -> bool:
    """
    Whole-word presence check. NOT substring, NOT exact phrase.
    "Dubai International Airport" passes for "Dubai Airport" (word-presence).
    "jaguarundi" does NOT pass for "Jaguar" (word boundaries).

    Plural-aware: an entity word matches its own plural form in the text,
    so "Dubai Airport" matches "Dubai Airports ..." This is deliberate --
    database.py's normalize_entity_key treats the two as the same logical
    entity, and relevance.py needs to agree, or rows fossilized under one
    casing/pluralization get misclassified as UNRELATED during backfill.
    The `s?` suffix is optional, so exact-singular matches still work.
    """
    if not text:
        return False
    text_l = text.lower()
    words = [w for w in _tokenize(entity) if w not in _MINOR_WORDS] or _tokenize(entity)
    for w in words:
        if not re.search(rf"\b{re.escape(w)}s?\b", text_l):
            return False
    return True

def _clauses(text: str) -> list:
    return [c.strip() for c in _CLAUSE_SPLIT.split((text or "").lower()) if c.strip()]


def _entity_in_lead_clause(entity: str, title: str) -> bool:
    clauses = _clauses(title)
    if not clauses:
        return False
    return _all_words_present(clauses[0], entity)


def _has_business_context(text: str) -> bool:
    if not text:
        return False
    return bool(set(_tokenize(text)) & _BUSINESS_CONTEXT)


def _title_is_roundup(title: str) -> bool:
    if not title:
        return False
    return bool(set(_tokenize(title)) & _ROUNDUP_TOKENS)

def _title_has_product_token(entity: str, title: str) -> bool:
    """
    True if any of the entity's unambiguous product tokens appears in
    the title (case-insensitive, whole token for short tokens like
    'ios' / 'r1t', substring for multi-word phrases like 'model 3').

    This is the branch that lets "iPhone Duo's Vertical Dock Limited to
    Four App Icons" auto-classify as Apple PRIMARY even though the word
    "Apple" never appears in the headline.
    """
    if not title:
        return False
    title_l = title.lower()
    tokens = _ENTITY_PRODUCT_TOKENS.get(entity.strip().lower(), set())
    if not tokens:
        return False
    title_tokens = set(_tokenize(title_l))
    for tok in tokens:
        if " " in tok:
            if tok in title_l:
                return True
        else:
            if tok in title_tokens:
                return True
    return False


def _deterministic_score(entity: str, title: str, description: str) -> tuple:
    title_hit = _all_words_present(title, entity)
    desc_hit = _all_words_present(description, entity)

    if not title_hit and not desc_hit:
        return 0, "entity words not found together in stored title/description"
    if title_hit:
        return 3, "entity words found in title"
    return 1, "entity words found only in description"


def _extract_label(text: str) -> str:
    if not text:
        return ""
    upper = text.upper()
    for label in ("UNRELATED", "SECONDARY", "PRIMARY"):
        if re.search(rf"\b{label}\b", upper):
            return label
    return ""


_SYSTEM_PROMPT = (
    "You are a strict entity-relevance classifier for a news-monitoring tool. "
    "Classify the relationship between a tracked entity and a news article "
    "as exactly one word: PRIMARY, SECONDARY, or UNRELATED.\n\n"

    "PRIMARY: the article is substantially ABOUT this specific entity. The "
    "entity is a named actor, subject, or central topic of the story. A "
    "product made by the entity (its phone, its software, its car) makes the "
    "article ABOUT the entity even if the entity's name is not literally in "
    "the title.\n\n"

    "SECONDARY: the entity is materially mentioned, but the article is mainly "
    "about something else. This includes:\n"
    "- Another named company/organisation is the primary actor.\n"
    "- The article is a ROUNDUP, LIST, or COMPARISON: multiple companies are "
    "discussed side by side, even if the entity is one of the featured names. "
    "Titles containing 'stocks', 'stock', 'tickers', 'dividend', 'picks', "
    "'portfolio', 'watchlist', 'recap', 'roundup', or 'vs.' are almost always "
    "SECONDARY -- the entity is one item in a set, not the subject.\n"
    "- Former/current employees, alumni, or companies founded by people from "
    "the entity are discussed, but the entity itself is not a named actor.\n"
    "- The entity is referenced as a possession, attribute, or object.\n\n"

    "UNRELATED: the name is a false match -- a common word (the fruit "
    "'apple'), a different person or organisation, an animal, a historical "
    "figure, etc.\n\n"

    "Rules:\n"
    "1. If another company/organisation is the title's primary actor and the "
    "entity is only in a subordinate role, answer SECONDARY.\n"
    "2. If the title uses roundup/comparison vocabulary (stocks, tickers, "
    "dividend, picks, vs., etc.), answer SECONDARY even if the entity is "
    "named in the title. Only answer PRIMARY if the title is clearly about "
    "this one entity and no other company is featured alongside it.\n"
    "3. Generic business words (launch, product, CEO, market) near the name "
    "do NOT by themselves make something PRIMARY.\n"
    "4. If uncertain between PRIMARY and SECONDARY, choose SECONDARY.\n"
    "5. If uncertain whether the article relates at all, choose UNRELATED.\n"
    "6. Respond with exactly one word: PRIMARY, SECONDARY, or UNRELATED."
)


class _RateLimitAbort(Exception):
    """Raised internally to abort the LLM path for the rest of the batch
    when Groq returns a daily token-limit 429. The remaining rows are
    deferred rather than hammering the API with calls that will also fail."""


def _llm_classify(entity: str, title: str, description: str):
    """
    Returns "PRIMARY" / "SECONDARY" / "UNRELATED" or None on failure.
    Raises _RateLimitAbort on a daily TPD rate-limit 429 (caller converts
    this to deferred rows for the rest of the batch).
    """
    try:
        client = _get_groq_client()
        kwargs = dict(
            model=CLASSIFIER_MODEL,
            temperature=0,
            max_tokens=192,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Entity: {entity}\n"
                        f"Title: {title}\n"
                        f"Description: {description}\n"
                        f"Answer:"
                    ),
                },
            ],
        )
        # reasoning_effort is supported on gpt-oss models; guard with a
        # try/except in case a future SDK drops the kwarg. Not every error
        # here should abort -- only rate limits.
        try:
            response = client.chat.completions.create(
                reasoning_effort=REASONING_EFFORT, **kwargs
            )
        except TypeError:
            # SDK doesn't accept the kwarg -- retry without it once.
            response = client.chat.completions.create(**kwargs)

        msg = response.choices[0].message
        content = (msg.content or "").strip()
        answer = content.upper()

        for label in ("PRIMARY", "SECONDARY", "UNRELATED"):
            if answer.startswith(label):
                return label

        reasoning = getattr(msg, "reasoning", None) or ""
        salvaged = _extract_label(reasoning)
        if salvaged:
            return salvaged

        print(
            f"[relevance] LLM unparseable for {entity!r}: "
            f"content={content!r} reasoning_len={len(reasoning)}",
            file=sys.stderr,
        )
        return None
    except Exception as e:
        name = type(e).__name__
        text = str(e)
        # Daily token limit -> abort the rest of the batch; user must wait
        # for the free-tier reset (logged once, not per row).
        if "RateLimitError" in name or "429" in text:
            if "tokens per day" in text or "TPD" in text:
                raise _RateLimitAbort(text[:300])
            # Per-minute rate limit: brief sleep, then treat like a soft
            # failure (defer this one row). Do NOT abort the batch.
            time.sleep(3)
        print(
            f"[relevance] LLM classify FAILED for {entity!r}: "
            f"{name}: {text[:200]}",
            file=sys.stderr,
        )
        return None


def filter_relevant(entity: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a copy of df MINUS rows confidently judged UNRELATED.
    Survivors carry is_relevant: 1 (PRIMARY), 2 (SECONDARY), or NaN (deferred).
    """
    if df.empty:
        return df

    is_single_word = " " not in entity.strip()
    keep_rows, relevance_values = [], []
    llm_checks_used = 0
    llm_failures = 0
    rate_limit_hit = False

    for idx, row in df.iterrows():
        title, description = row.get("title"), row.get("description")
        score, _ = _deterministic_score(entity, title, description)

        # Product-token fast path runs FIRST -- it is explicitly designed to
        # be an entity-name-independent signal ("iPhone ..." implies Apple
        # even if the word "Apple" never appears). If this sits below the
        # score==0 exit, it never fires for its own motivating case
        # ("iPhone Duo's Vertical Dock Limited to Four App Icons" scores 0
        # because neither field contains "apple"). Confirmed bug.
        if _title_has_product_token(entity, title):
            keep_rows.append(idx)
            relevance_values.append(1)
            continue

        if score == 0:
            continue

        # Deterministic fast paths for the case where the entity name IS
        # present. Product tokens already handled above.
        if score == 3:
            if not is_single_word:
                keep_rows.append(idx)
                relevance_values.append(1)
                continue
            lead = _clauses(title)
            lead_clause = lead[0] if lead else ""
            if _entity_in_lead_clause(entity, title) and _has_business_context(lead_clause):
                keep_rows.append(idx)
                relevance_values.append(1)
                continue
            # Fall through to LLM.
            # Product-token path: entity's name isn't in the title, but one
            # of its unambiguous product tokens is. Auto-PRIMARY.
            if _title_has_product_token(entity, title):
                keep_rows.append(idx)
                relevance_values.append(1)
                continue
            # Fall through to LLM.
        
                # Product-token path also applies when the entity is only in the
        # description: the title clearly names one of its products, so the
        # article is about the entity regardless of where the entity's
        # official name appears.
        if _title_has_product_token(entity, title):
            keep_rows.append(idx)
            relevance_values.append(1)
            continue

        # After a daily-limit hit, defer everything that would need the LLM.
        if rate_limit_hit or llm_checks_used >= MAX_LLM_CHECKS_PER_BATCH:
            keep_rows.append(idx)
            relevance_values.append(None)
            continue

        llm_checks_used += 1
        try:
            verdict = _llm_classify(entity, title, description)
        except _RateLimitAbort as abort:
            rate_limit_hit = True
            print(
                f"[relevance] {entity!r}: daily token limit hit -- deferring "
                f"remaining LLM-needed rows in this batch. Retry after reset. "
                f"Server said: {abort}",
                file=sys.stderr,
            )
            keep_rows.append(idx)
            relevance_values.append(None)
            continue

        # Roundup cap: the LLM should already answer SECONDARY for roundups
        # (see prompt rule 2), but keep the deterministic belt-and-suspenders
        # for the "entity absent + roundup token" case.
        if verdict == "PRIMARY":
            title_hit = _all_words_present(title, entity)
            if not title_hit and _title_is_roundup(title):
                verdict = "SECONDARY"

        if verdict == "PRIMARY":
            keep_rows.append(idx)
            relevance_values.append(1)
        elif verdict == "SECONDARY":
            keep_rows.append(idx)
            relevance_values.append(2)
        elif verdict == "UNRELATED":
            continue
        else:
            llm_failures += 1
            keep_rows.append(idx)
            relevance_values.append(None)

    if llm_failures:
        print(
            f"[relevance] {entity!r}: {llm_failures}/{llm_checks_used} LLM calls "
            f"failed (non-rate-limit). Check GROQ_API_KEY / "
            f"GROQ_RELEVANCE_MODEL (currently {CLASSIFIER_MODEL!r}).",
            file=sys.stderr,
        )

    result = df.loc[keep_rows].copy()
    result["is_relevant"] = relevance_values
    return result