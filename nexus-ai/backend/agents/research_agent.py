"""
NEXUS AI — Research Agent
Web research agent using DuckDuckGo search with Playwright scraping.
Summarizes findings with Ollama for comprehensive research reports.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import ollama as ollama_client
from loguru import logger

from backend.config import get_settings

settings = get_settings()


async def research(
    query: str,
    model: Optional[str] = None,
    max_results: int = 3,
) -> Dict[str, Any]:
    """
    Perform web research on a query.

    Pipeline:
    1. Search DuckDuckGo for relevant results
    2. Scrape top N results with Playwright
    3. Summarize findings with Ollama
    4. Return structured research report

    Args:
        query: Research question or topic.
        model: Ollama model for summarization.
        max_results: Maximum number of search results to analyze.

    Returns:
        Dict with query, sources, summary, and key_facts.
    """
    model = model or settings.MODEL_ANALYSIS
    logger.info(f"Research Agent: researching '{query[:80]}…'")

    # 1. Search
    search_results = await _search_duckduckgo(query, max_results)

    if not search_results:
        # Fallback: use Ollama's knowledge directly
        return await _research_from_llm(query, model)

    # 2. Scrape
    scraped_contents = []
    for result in search_results:
        content = await _scrape_page(result["url"])
        if content:
            scraped_contents.append({
                "title": result["title"],
                "url": result["url"],
                "content": content[:3000],  # Cap per source
            })

    # 3. Summarize
    summary, key_facts = await _summarize_research(query, scraped_contents, model)

    sources = [{"title": r["title"], "url": r["url"]} for r in search_results]

    return {
        "query": query,
        "sources": sources,
        "summary": summary,
        "key_facts": key_facts,
        "sources_scraped": len(scraped_contents),
    }


async def _search_duckduckgo(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    Search DuckDuckGo using the duckduckgo-search library.

    Returns:
        List of dicts with title, url, and snippet.
    """
    try:
        from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", r.get("link", "")),
                    "snippet": r.get("body", r.get("snippet", "")),
                })

        logger.info(f"DuckDuckGo returned {len(results)} results for '{query[:50]}'")
        return results

    except ImportError:
        logger.warning("duckduckgo-search not installed")
        return []
    except Exception as exc:
        logger.error(f"DuckDuckGo search failed: {exc}")
        return []


async def _scrape_page(url: str) -> str:
    """
    Scrape text content from a URL using Playwright.

    Args:
        url: The page URL to scrape.

    Returns:
        Extracted text content (truncated to 5000 chars).
    """
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()

            await page.goto(url, wait_until="domcontentloaded", timeout=10000)
            await asyncio.sleep(1)  # Allow dynamic content to load

            # Try to get main content, fall back to body
            content = ""
            for selector in ["article", "main", ".content", "#content", "body"]:
                element = await page.query_selector(selector)
                if element:
                    content = await element.inner_text()
                    if len(content) > 100:
                        break

            await browser.close()
            return content[:5000]

    except Exception as exc:
        logger.debug(f"Scraping failed for {url}: {exc}")
        return ""


async def _summarize_research(
    query: str,
    sources: List[Dict[str, str]],
    model: str,
) -> tuple:
    """
    Use Ollama to synthesize research findings into a summary and key facts.

    Returns:
        Tuple of (summary_text, key_facts_list).
    """
    if not sources:
        return "No sources could be scraped for this query.", []

    source_text = ""
    for i, src in enumerate(sources, 1):
        source_text += f"\n--- Source {i}: {src['title']} ---\n{src['content'][:2000]}\n"

    prompt = f"""You are a professional research analyst. Based on the following sources, provide a comprehensive research summary.

Research Query: {query}

Sources:
{source_text}

Provide:
1. A detailed summary paragraph (5-8 sentences synthesizing all sources)
2. 5-7 key facts or findings (each as a single sentence)

Format your response as:
SUMMARY:
<your comprehensive summary>

KEY FACTS:
• <fact 1>
• <fact 2>
• <fact 3>
• <fact 4>
• <fact 5>"""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3, "num_predict": 1024},
        )

        text = response["message"]["content"]
        return _parse_research_response(text)

    except Exception as exc:
        logger.error(f"Research summarization failed: {exc}")
        return "Research completed but summarization failed.", []


async def _research_from_llm(query: str, model: str) -> Dict[str, Any]:
    """
    Fallback: use Ollama's built-in knowledge when web search fails.

    Args:
        query: The research query.
        model: Ollama model.

    Returns:
        Research result dict.
    """
    prompt = f"""Research the following topic and provide a comprehensive answer:

Topic: {query}

Provide:
1. A detailed summary (5-8 sentences)
2. 5 key facts

Format as:
SUMMARY:
<summary>

KEY FACTS:
• <fact 1>
• <fact 2>
• <fact 3>
• <fact 4>
• <fact 5>

Note: This response is based on training data, not live web sources."""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.4, "num_predict": 1024},
        )
        summary, key_facts = _parse_research_response(response["message"]["content"])

        return {
            "query": query,
            "sources": [],
            "summary": summary + "\n\n(Note: Based on AI knowledge, not live web sources.)",
            "key_facts": key_facts,
            "sources_scraped": 0,
        }

    except Exception as exc:
        logger.error(f"LLM research fallback failed: {exc}")
        return {
            "query": query,
            "sources": [],
            "summary": f"Research failed: {str(exc)}",
            "key_facts": [],
            "sources_scraped": 0,
        }


def _parse_research_response(text: str) -> tuple:
    """Parse structured research response into summary and key facts."""
    summary = ""
    facts: List[str] = []

    current_section = None
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue

        if line.upper().startswith("SUMMARY:"):
            current_section = "summary"
            rest = line[8:].strip()
            if rest:
                summary = rest
            continue
        elif line.upper().startswith("KEY FACTS:"):
            current_section = "facts"
            continue

        if current_section == "summary":
            summary += (" " + line) if summary else line
        elif current_section == "facts" and (line.startswith("•") or line.startswith("-") or line.startswith("*")):
            facts.append(line.lstrip("•-* ").strip())

    if not summary:
        summary = "Research completed."
    if not facts:
        facts = ["No specific facts extracted."]

    return summary, facts
