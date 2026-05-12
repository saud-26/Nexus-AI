"""
NEXUS AI — Email Agent
Gmail integration via OAuth2 using google-auth libraries.
Fetches emails, classifies priority, summarizes, and drafts replies using Ollama.
"""

from __future__ import annotations

import base64
import json
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional

import ollama as ollama_client
from loguru import logger

from backend.config import get_settings

settings = get_settings()

# Token storage path
TOKEN_PATH = Path(settings.CACHE_DIR) / "gmail_token.json"
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
]


def _get_gmail_service():
    """
    Authenticate and return a Gmail API service client.

    Uses OAuth2 flow with stored refresh tokens. Requires GOOGLE_CLIENT_ID
    and GOOGLE_CLIENT_SECRET in .env.

    Returns:
        Gmail API service object, or None if auth fails.
    """
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        creds = None

        # Load existing token
        if TOKEN_PATH.exists():
            creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

        # Refresh or re-authenticate
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not settings.GOOGLE_CLIENT_ID or settings.GOOGLE_CLIENT_ID == "your_google_oauth_client_id":
                    logger.warning("Google OAuth not configured — email agent unavailable")
                    return None

                client_config = {
                    "installed": {
                        "client_id": settings.GOOGLE_CLIENT_ID,
                        "client_secret": settings.GOOGLE_CLIENT_SECRET,
                        "redirect_uris": [settings.GMAIL_REDIRECT_URI],
                        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                        "token_uri": "https://oauth2.googleapis.com/token",
                    }
                }

                flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
                creds = flow.run_local_server(port=0)

            # Save token for future use
            TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
            TOKEN_PATH.write_text(creds.to_json())

        service = build("gmail", "v1", credentials=creds)
        logger.info("Gmail service authenticated successfully")
        return service

    except ImportError:
        logger.warning("Google API libraries not installed — email agent unavailable")
        return None
    except Exception as exc:
        logger.error(f"Gmail authentication failed: {exc}")
        return None


async def handle_email_request(message: str, model: str) -> Dict[str, Any]:
    """
    Process an email-related user request.

    Handles: fetch inbox, summarize emails, classify priority, draft replies.

    Args:
        message: User's natural language request.
        model: Ollama model for AI processing.

    Returns:
        Dict with summary, emails list, and any drafted replies.
    """
    message_lower = message.lower()

    if any(kw in message_lower for kw in ["fetch", "check", "inbox", "read", "get"]):
        return await fetch_and_analyze(n=10, model=model)
    elif any(kw in message_lower for kw in ["reply", "respond", "draft"]):
        return {"summary": "Draft reply feature — specify the email to reply to.", "emails": []}
    elif any(kw in message_lower for kw in ["send", "compose", "write"]):
        return {"summary": "Email composition — specify recipient, subject, and content.", "emails": []}
    else:
        return await fetch_and_analyze(n=5, model=model)


async def fetch_and_analyze(n: int = 10, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Fetch the last N emails from Gmail and analyze each with Ollama.

    For each email:
    - Extract sender, subject, body snippet
    - Classify priority (high/medium/low) using AI
    - Generate summary
    - Suggest reply

    Args:
        n: Number of emails to fetch.
        model: Ollama model for analysis.

    Returns:
        Dict with summary and analyzed email list.
    """
    model = model or settings.MODEL_CHAT
    service = _get_gmail_service()

    if service is None:
        return {
            "summary": "Gmail not connected. Configure Google OAuth credentials in .env to enable email features.",
            "emails": [],
            "error": "gmail_not_configured",
        }

    try:
        results = service.users().messages().list(
            userId="me", maxResults=n, labelIds=["INBOX"]
        ).execute()

        messages = results.get("messages", [])
        if not messages:
            return {"summary": "No new emails in inbox.", "emails": []}

        analyzed_emails: List[Dict[str, Any]] = []

        for msg_meta in messages:
            msg = service.users().messages().get(
                userId="me", id=msg_meta["id"], format="full"
            ).execute()

            email_data = _parse_email(msg)
            ai_analysis = _analyze_email_with_ai(email_data, model)
            email_data.update(ai_analysis)
            analyzed_emails.append(email_data)

        summary = f"Analyzed {len(analyzed_emails)} emails. "
        high_priority = sum(1 for e in analyzed_emails if e.get("priority") == "high")
        if high_priority:
            summary += f"{high_priority} high-priority email(s) require attention."

        return {
            "summary": summary,
            "emails": analyzed_emails,
            "total": len(analyzed_emails),
        }

    except Exception as exc:
        logger.error(f"Email fetch failed: {exc}")
        return {
            "summary": f"Failed to fetch emails: {str(exc)}",
            "emails": [],
            "error": str(exc),
        }


def _parse_email(msg: Dict) -> Dict[str, Any]:
    """Extract structured data from a Gmail message object."""
    headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}

    # Extract body snippet
    snippet = msg.get("snippet", "")

    # Try to get full body text
    body = ""
    payload = msg.get("payload", {})
    if "body" in payload and payload["body"].get("data"):
        body = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="ignore")
    elif "parts" in payload:
        for part in payload["parts"]:
            if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
                body = base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="ignore")
                break

    return {
        "id": msg["id"],
        "sender": headers.get("from", "Unknown"),
        "subject": headers.get("subject", "No Subject"),
        "date": headers.get("date", ""),
        "snippet": snippet,
        "body": body[:2000] if body else snippet,  # Cap at 2000 chars
        "labels": msg.get("labelIds", []),
    }


def _analyze_email_with_ai(email_data: Dict, model: str) -> Dict[str, Any]:
    """
    Use Ollama to classify priority, summarize, and suggest a reply.

    Args:
        email_data: Parsed email dictionary.
        model: Ollama model to use.

    Returns:
        Dict with priority, ai_summary, and suggested_reply.
    """
    prompt = f"""Analyze this email and provide:
1. Priority level: HIGH, MEDIUM, or LOW
2. A one-sentence summary
3. A brief suggested reply (2-3 sentences)

Format your response as:
PRIORITY: <HIGH|MEDIUM|LOW>
SUMMARY: <one sentence summary>
REPLY: <suggested reply>

Email:
From: {email_data['sender']}
Subject: {email_data['subject']}
Content: {email_data['body'][:1000]}"""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3, "num_predict": 256},
        )

        text = response["message"]["content"]
        return _parse_email_analysis(text)

    except Exception as exc:
        logger.error(f"Email AI analysis failed: {exc}")
        return {
            "priority": "medium",
            "ai_summary": email_data["snippet"][:100],
            "suggested_reply": "Thank you for your email. I will review and respond shortly.",
        }


def _parse_email_analysis(text: str) -> Dict[str, Any]:
    """Parse AI email analysis response."""
    priority = "medium"
    summary = ""
    reply = ""

    for line in text.strip().split("\n"):
        line = line.strip()
        if line.upper().startswith("PRIORITY:"):
            p = line[9:].strip().lower()
            if "high" in p:
                priority = "high"
            elif "low" in p:
                priority = "low"
            else:
                priority = "medium"
        elif line.upper().startswith("SUMMARY:"):
            summary = line[8:].strip()
        elif line.upper().startswith("REPLY:"):
            reply = line[6:].strip()

    return {
        "priority": priority,
        "ai_summary": summary or "Email analyzed.",
        "suggested_reply": reply or "Thank you for your email.",
    }


def draft_reply(service, original_msg_id: str, reply_text: str) -> Optional[str]:
    """
    Create a draft reply in Gmail.

    Args:
        service: Gmail API service.
        original_msg_id: ID of the original message to reply to.
        reply_text: The reply body text.

    Returns:
        Draft ID if successful, None otherwise.
    """
    try:
        original = service.users().messages().get(
            userId="me", id=original_msg_id, format="metadata",
            metadataHeaders=["From", "Subject", "Message-ID"],
        ).execute()

        headers = {h["name"]: h["value"] for h in original.get("payload", {}).get("headers", [])}
        to = headers.get("From", "")
        subject = headers.get("Subject", "")
        if not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"

        message = MIMEText(reply_text)
        message["to"] = to
        message["subject"] = subject
        message["In-Reply-To"] = headers.get("Message-ID", "")

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")
        draft = service.users().drafts().create(
            userId="me",
            body={"message": {"raw": raw, "threadId": original.get("threadId")}},
        ).execute()

        logger.info(f"Draft reply created: {draft['id']}")
        return draft["id"]

    except Exception as exc:
        logger.error(f"Failed to create draft reply: {exc}")
        return None
