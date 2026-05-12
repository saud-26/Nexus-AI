"""
NEXUS AI — Playwright Browser Wrapper
High-level async browser automation utilities built on Playwright.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from backend.config import get_settings

settings = get_settings()


class BrowserSession:
    """
    Managed async browser session using Playwright.
    Provides high-level methods for common browser operations.
    """

    def __init__(self) -> None:
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None

    async def start(self, headless: bool = True) -> None:
        """Launch browser and create a new page."""
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=headless)
        self._context = await self._browser.new_context(
            viewport={"width": 1280, "height": 720},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            ),
        )
        self._page = await self._context.new_page()
        logger.info("Browser session started")

    async def stop(self) -> None:
        """Close browser and cleanup resources."""
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None
        logger.info("Browser session stopped")

    async def navigate(self, url: str, wait_until: str = "domcontentloaded") -> None:
        """Navigate to a URL."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        await self._page.goto(url, wait_until=wait_until, timeout=15000)
        logger.debug(f"Navigated to: {url}")

    async def click(self, selector: str, timeout: int = 5000) -> None:
        """Click an element by CSS selector."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        await self._page.click(selector, timeout=timeout)
        logger.debug(f"Clicked: {selector}")

    async def fill(self, selector: str, value: str, timeout: int = 5000) -> None:
        """Fill a text input by CSS selector."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        await self._page.fill(selector, value, timeout=timeout)
        logger.debug(f"Filled {selector} with: {value[:30]}…")

    async def scrape_text(self, selector: str = "body") -> str:
        """Extract text content from an element."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        element = await self._page.query_selector(selector)
        if element:
            return await element.inner_text()
        return ""

    async def screenshot(self, filename: str = "screenshot.png") -> str:
        """Take a screenshot and save to cache directory."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        path = str(Path(settings.CACHE_DIR) / filename)
        await self._page.screenshot(path=path)
        logger.debug(f"Screenshot saved: {path}")
        return path

    async def get_page_title(self) -> str:
        """Get the current page title."""
        if not self._page:
            return ""
        return await self._page.title()

    async def wait_for_selector(self, selector: str, timeout: int = 10000) -> None:
        """Wait for an element to appear on the page."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        await self._page.wait_for_selector(selector, timeout=timeout)

    async def evaluate(self, expression: str) -> Any:
        """Evaluate JavaScript in the browser context."""
        if not self._page:
            raise RuntimeError("Browser session not started")
        return await self._page.evaluate(expression)

    async def download_file(self, url: str, filename: str) -> str:
        """Download a file from a URL."""
        if not self._page:
            raise RuntimeError("Browser session not started")

        download_path = str(Path(settings.CACHE_DIR) / filename)
        async with self._page.expect_download() as download_info:
            await self._page.goto(url)
        download = await download_info.value
        await download.save_as(download_path)
        logger.info(f"Downloaded: {download_path}")
        return download_path
