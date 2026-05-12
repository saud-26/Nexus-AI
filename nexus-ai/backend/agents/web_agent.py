"""
NEXUS AI — Web Automation Agent
Playwright-based async browser control agent.
Converts natural language instructions to browser actions via Ollama.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import ollama as ollama_client
from loguru import logger

from backend.config import get_settings

settings = get_settings()


async def execute_browser_task(
    instruction: str,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute a browser automation task from a natural language instruction.

    Pipeline:
    1. Use Ollama to convert instruction to structured Playwright steps
    2. Execute each step using async_playwright
    3. Return scraped data, screenshots, or action results

    Args:
        instruction: Natural language browser task description.
        model: Ollama model for step generation.

    Returns:
        Dict with summary, steps_executed, scraped_data, and screenshot_path.
    """
    model = model or settings.MODEL_CHAT
    logger.info(f"Web Agent: processing '{instruction[:80]}…'")

    # 1. Convert instruction to browser steps
    steps = await _instruction_to_steps(instruction, model)
    if not steps:
        return {
            "summary": "Could not interpret the browser instruction.",
            "steps_executed": [],
            "error": "step_generation_failed",
        }

    # 2. Execute steps
    result = await _execute_steps(steps)
    result["instruction"] = instruction
    return result


async def _instruction_to_steps(instruction: str, model: str) -> List[Dict[str, Any]]:
    """
    Use Ollama to convert a natural language instruction into structured browser steps.

    Returns:
        List of step dicts with action, selector/url, and value fields.
    """
    prompt = f"""Convert this browser instruction into a JSON array of steps.

Each step should have:
- "action": one of "navigate", "click", "fill", "scrape", "screenshot", "wait"
- "selector": CSS selector (for click, fill, scrape)
- "url": URL (for navigate)
- "value": text to fill (for fill action)
- "description": human-readable description of the step

Respond with ONLY a valid JSON array, no other text.

Instruction: {instruction}

Example output:
[
  {{"action": "navigate", "url": "https://example.com", "description": "Open website"}},
  {{"action": "fill", "selector": "#search", "value": "AI news", "description": "Type search query"}},
  {{"action": "click", "selector": "button[type=submit]", "description": "Click search button"}},
  {{"action": "scrape", "selector": ".results", "description": "Extract search results"}}
]"""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 1024},
        )

        text = response["message"]["content"].strip()

        # Extract JSON from response (handle markdown code blocks)
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        steps = json.loads(text)
        logger.info(f"Generated {len(steps)} browser steps")
        return steps

    except json.JSONDecodeError as exc:
        logger.error(f"Failed to parse browser steps JSON: {exc}")
        return []
    except Exception as exc:
        logger.error(f"Step generation failed: {exc}")
        return []


async def _execute_steps(steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Execute a list of browser automation steps using Playwright.

    Args:
        steps: List of step dictionaries.

    Returns:
        Result dict with steps_executed, scraped_data, and any errors.
    """
    executed: List[Dict[str, Any]] = []
    scraped_data: List[str] = []
    screenshot_path: Optional[str] = None

    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                viewport={"width": 1280, "height": 720},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            )
            page = await context.new_page()

            for i, step in enumerate(steps):
                action = step.get("action", "")
                description = step.get("description", f"Step {i+1}")

                try:
                    if action == "navigate":
                        url = step.get("url", "")
                        await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                        executed.append({"step": i + 1, "action": action, "status": "success", "description": description})

                    elif action == "click":
                        selector = step.get("selector", "")
                        await page.click(selector, timeout=5000)
                        executed.append({"step": i + 1, "action": action, "status": "success", "description": description})

                    elif action == "fill":
                        selector = step.get("selector", "")
                        value = step.get("value", "")
                        await page.fill(selector, value, timeout=5000)
                        executed.append({"step": i + 1, "action": action, "status": "success", "description": description})

                    elif action == "scrape":
                        selector = step.get("selector", "body")
                        element = await page.query_selector(selector)
                        if element:
                            text = await element.inner_text()
                            scraped_data.append(text[:5000])  # Cap scraped text
                        executed.append({"step": i + 1, "action": action, "status": "success", "description": description})

                    elif action == "screenshot":
                        ss_path = str(Path(settings.CACHE_DIR) / f"screenshot_{i}.png")
                        await page.screenshot(path=ss_path)
                        screenshot_path = ss_path
                        executed.append({"step": i + 1, "action": action, "status": "success", "path": ss_path, "description": description})

                    elif action == "wait":
                        wait_time = step.get("value", 2)
                        await asyncio.sleep(float(wait_time))
                        executed.append({"step": i + 1, "action": action, "status": "success", "description": description})

                    else:
                        executed.append({"step": i + 1, "action": action, "status": "skipped", "reason": "unknown_action"})

                except Exception as step_exc:
                    logger.warning(f"Step {i+1} failed: {step_exc}")
                    executed.append({
                        "step": i + 1,
                        "action": action,
                        "status": "failed",
                        "error": str(step_exc),
                        "description": description,
                    })

            await browser.close()

    except ImportError:
        logger.error("Playwright not installed. Run: playwright install chromium")
        return {
            "summary": "Playwright not installed. Run: pip install playwright && playwright install chromium",
            "steps_executed": [],
            "error": "playwright_not_installed",
        }
    except Exception as exc:
        logger.error(f"Browser execution failed: {exc}")
        return {
            "summary": f"Browser automation failed: {str(exc)}",
            "steps_executed": executed,
            "error": str(exc),
        }

    success_count = sum(1 for s in executed if s.get("status") == "success")
    summary = f"Executed {success_count}/{len(steps)} browser steps successfully."
    if scraped_data:
        summary += f" Scraped {len(scraped_data)} element(s)."

    return {
        "summary": summary,
        "steps_executed": executed,
        "scraped_data": scraped_data,
        "screenshot_path": screenshot_path,
    }


async def scrape_url(url: str) -> str:
    """
    Simple utility to scrape text content from a URL.

    Args:
        url: The URL to scrape.

    Returns:
        Extracted text content.
    """
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            content = await page.inner_text("body")
            await browser.close()
            return content[:10000]  # Cap at 10k chars

    except Exception as exc:
        logger.error(f"Scraping failed for {url}: {exc}")
        return ""
