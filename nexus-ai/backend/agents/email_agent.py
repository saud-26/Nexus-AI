"""
NEXUS AI — Email Agent
Gmail integration via OAuth2 using google-auth libraries.
Fetches emails, classifies priority, summarizes, and drafts replies using Ollama.
"""

from __future__ import annotations

import base64
import json
import re
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import ollama as ollama_client
from loguru import logger

from backend.config import get_settings

settings = get_settings()

# Token storage path
TOKEN_PATH = Path(settings.CACHE_DIR) / "gmail_token.json"
EMAIL_PATTERN = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
]


def _gmail_setup_error(reason: str) -> Dict[str, Any]:
    return {
        "summary": (
            "Gmail is not connected. Create a Google Cloud OAuth Desktop client, "
            "put its GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env, then restart the backend. "
            "Do not reuse the OAuth client that Google already rejected."
        ),
        "emails": [],
        "error": "gmail_not_configured",
        "details": reason,
    }


def _is_sent_mail_query(message_lower: str) -> bool:
    """Detect requests about already-sent mail without confusing them with compose requests."""
    if re.search(r"\b(sent|outbox)\b", message_lower):
        return True

    historical_words = r"(latest|last|recent|check|read|get|who|whom|content|what)"
    return bool(
        re.search(rf"\b{historical_words}\b.*\bsend\b", message_lower)
        or re.search(rf"\bsend\b.*\b{historical_words}\b", message_lower)
    )


def _is_outgoing_email_request(message: str) -> bool:
    message_lower = message.lower()
    if re.search(rf"\b(send|compose|write|draft)\b", message_lower) and re.search(EMAIL_PATTERN, message):
        return True
    return bool(re.search(r"\b(send|compose|write|draft)\s+(an?\s+)?email\b", message_lower))


def _should_send_email(message_lower: str) -> bool:
    hold_phrases = [
        "do not send",
        "don't send",
        "dont send",
        "not send",
        "until i confirm",
        "after i confirm",
        "save as draft",
        "create a draft",
        "draft only",
    ]
    if any(phrase in message_lower for phrase in hold_phrases):
        return False
    return bool(re.search(r"\bsend\b", message_lower))


def _is_placeholder(value: str) -> bool:
    return value.strip().lower().startswith("your_google_oauth")


def _load_oauth_client_config() -> Optional[Dict[str, Any]]:
    secret_file = settings.GOOGLE_CLIENT_SECRET_FILE.strip()
    if secret_file:
        path = Path(secret_file).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if not path.exists():
            logger.warning(f"Google OAuth client secret file not found: {path}")
            return None

        client_config = json.loads(path.read_text(encoding="utf-8"))
        if "installed" not in client_config and "web" not in client_config:
            logger.warning("Google OAuth client secret file must contain an installed or web client")
            return None
        return client_config

    if not settings.GOOGLE_CLIENT_ID or _is_placeholder(settings.GOOGLE_CLIENT_ID):
        logger.warning("Google OAuth not configured — email agent unavailable")
        return None
    if not settings.GOOGLE_CLIENT_SECRET or _is_placeholder(settings.GOOGLE_CLIENT_SECRET):
        logger.warning("Google OAuth client secret missing — email agent unavailable")
        return None

    return {
        "installed": {
            "client_id": settings.GOOGLE_CLIENT_ID,
            "client_secret": settings.GOOGLE_CLIENT_SECRET,
            "redirect_uris": [settings.GMAIL_REDIRECT_URI],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    }


def _local_oauth_server_options(client_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    client_type = "web" if "web" in client_config else "installed"
    if client_type == "installed":
        return {"port": 0, "host": "localhost"}

    redirect_uri = settings.GMAIL_REDIRECT_URI.strip()
    parsed = urlparse(redirect_uri)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
        logger.warning("For a web OAuth client, GMAIL_REDIRECT_URI must be a localhost HTTP URL")
        return None
    if parsed.path not in {"", "/"}:
        logger.warning("For a web OAuth client with run_local_server, use a root redirect URI like http://localhost:8080/")
        return None
    if parsed.port is None:
        logger.warning("For a web OAuth client, include a port in GMAIL_REDIRECT_URI, for example http://localhost:8080/")
        return None

    logger.info(f"Using web OAuth redirect URI: http://{parsed.hostname}:{parsed.port}/")
    return {"port": parsed.port, "host": parsed.hostname}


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
                client_config = _load_oauth_client_config()
                if client_config is None:
                    return None

                server_options = _local_oauth_server_options(client_config)
                if server_options is None:
                    return None

                flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
                logger.info("Starting local Google OAuth flow for Gmail")
                creds = flow.run_local_server(open_browser=True, **server_options)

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
        message = str(exc)
        if "invalid_client" in message.lower():
            logger.error(
                "Gmail authentication failed: Google rejected the configured OAuth client. "
                "Create a new Desktop OAuth client in Google Cloud, update .env, restart the backend, "
                "and delete the old gmail_token.json if it exists."
            )
        else:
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

    if _is_outgoing_email_request(message):
        return await compose_or_send_email(message, model, send_now=_should_send_email(message_lower))
    if _is_sent_mail_query(message_lower):
        n = 1 if any(kw in message_lower for kw in ["latest", "last", "recent"]) else 10
        return await fetch_and_analyze(n=n, model=model, label_id="SENT")
    if any(kw in message_lower for kw in ["fetch", "check", "inbox", "read", "get", "latest", "recent"]):
        n = 1 if any(kw in message_lower for kw in ["latest", "last", "recent"]) else 10
        return await fetch_and_analyze(n=n, model=model, label_id="INBOX")
    elif any(kw in message_lower for kw in ["reply", "respond", "draft"]):
        return {"summary": "Draft reply feature — specify the email to reply to.", "emails": []}
    elif any(kw in message_lower for kw in ["send", "compose", "write"]):
        return {"summary": "Email composition needs a recipient email address.", "emails": [], "error": "missing_recipient"}
    else:
        return await fetch_and_analyze(n=5, model=model, label_id="INBOX")


async def compose_or_send_email(message: str, model: str, send_now: bool) -> Dict[str, Any]:
    """Create a Gmail draft or send a new email from a natural-language prompt."""
    service = _get_gmail_service()
    if service is None:
        return _gmail_setup_error(
            "Google OAuth credentials are missing, invalid, deleted, or missing Gmail compose permission."
        )

    recipient = _extract_recipient(message)
    if not recipient:
        return {
            "summary": "I need a recipient email address before I can compose or send this email.",
            "emails": [],
            "error": "missing_recipient",
        }

    email_content = _generate_outgoing_email(message, model)
    subject = email_content["subject"]
    body = email_content["body"]
    raw = _build_raw_email(recipient, subject, body)

    try:
        if send_now:
            sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()
            logger.info(f"Email sent to {recipient}: {sent.get('id')}")
            return {
                "summary": f"Email sent to {recipient} with subject: {subject}",
                "emails": [],
                "sent_email": {
                    "id": sent.get("id"),
                    "to": recipient,
                    "subject": subject,
                    "body": body,
                },
            }

        draft = service.users().drafts().create(
            userId="me",
            body={"message": {"raw": raw}},
        ).execute()
        logger.info(f"Email draft created for {recipient}: {draft.get('id')}")
        return {
            "summary": f"Draft created for {recipient} with subject: {subject}",
            "emails": [],
            "draft": {
                "id": draft.get("id"),
                "to": recipient,
                "subject": subject,
                "body": body,
            },
        }
    except Exception as exc:
        logger.error(f"Email compose/send failed: {exc}")
        return {
            "summary": f"Failed to {'send' if send_now else 'draft'} email: {str(exc)}",
            "emails": [],
            "error": str(exc),
        }


def _extract_recipient(message: str) -> Optional[str]:
    match = re.search(EMAIL_PATTERN, message)
    return match.group(0) if match else None


def _extract_subject(message: str) -> Optional[str]:
    patterns = [
        r"\b(?:with\s+(?:the\s+)?)?subject\s*(?:is|:)\s*[\"“](?P<value>[^\"”]+)[\"”]",
        r"\b(?:with\s+(?:the\s+)?)?subject\s*[\"“](?P<value>[^\"”]+)[\"”]",
        r"\bwith\s+(?:the\s+)?subject\s+(?P<value>.+?)(?:\s+and\s+(?:the\s+)?(?:message|body|content)\b|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return _clean_extracted_text(match.group("value"))
    return None


def _extract_body(message: str) -> Optional[str]:
    patterns = [
        r"\b(?:message|body|content)\s*(?:is|:)?\s*[\"“](?P<value>[^\"”]+)[\"”]",
        r"\btell\s+(?:him|her|them)\s*:?\s*[\"“](?P<value>[^\"”]+)[\"”]",
        r"\btell\s+(?:him|her|them)\s+(?P<value>.+?)(?:\.\s*(?:use|make|keep|do not|don't)|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return _clean_extracted_text(match.group("value"))
    return None


def _clean_extracted_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" .\n\t\"'")


def _generate_outgoing_email(message: str, model: str) -> Dict[str, str]:
    subject = _extract_subject(message)
    body = _extract_body(message)

    if subject and body:
        return {"subject": subject, "body": body}

    prompt = f"""Write a concise professional email from this user request.
Return JSON only with exactly these keys: subject, body.
If the user supplied a subject, keep it. If the user supplied quoted message text, preserve its meaning.

User request:
{message}"""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 350},
        )
        content = response["message"]["content"].strip()
        parsed = _parse_json_object(content)
        generated_subject = _clean_extracted_text(str(parsed.get("subject", "")))
        generated_body = str(parsed.get("body", "")).strip()
        if generated_subject and generated_body:
            return {"subject": generated_subject, "body": generated_body}
    except Exception as exc:
        logger.error(f"Email generation failed: {exc}")

    return {
        "subject": subject or "Introduction",
        "body": body or "Hello,\n\nI am Saud Khan.\n\nBest regards,\nSaud Khan",
    }


def _parse_json_object(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _build_raw_email(recipient: str, subject: str, body: str) -> str:
    message = MIMEText(body, "plain", "utf-8")
    message["to"] = recipient
    message["subject"] = subject
    return base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")


async def fetch_and_analyze(n: int = 10, model: Optional[str] = None, label_id: str = "INBOX") -> Dict[str, Any]:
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
        return _gmail_setup_error(
            "Google OAuth credentials are missing, invalid, deleted, or not a Desktop client."
        )

    try:
        results = service.users().messages().list(userId="me", maxResults=n, labelIds=[label_id]).execute()

        messages = results.get("messages", [])
        if not messages:
            mailbox_name = "sent mail" if label_id == "SENT" else "inbox"
            return {"summary": f"No emails found in {mailbox_name}.", "emails": []}

        analyzed_emails: List[Dict[str, Any]] = []

        for msg_meta in messages:
            msg = service.users().messages().get(
                userId="me", id=msg_meta["id"], format="full"
            ).execute()

            email_data = _parse_email(msg)
            ai_analysis = _analyze_email_with_ai(email_data, model)
            email_data.update(ai_analysis)
            analyzed_emails.append(email_data)

        if label_id == "SENT":
            latest = analyzed_emails[0]
            summary = (
                f"Latest sent email was to {latest.get('recipient', 'Unknown')} "
                f"with subject: {latest.get('subject', 'No Subject')}. "
                f"{latest.get('ai_summary') or latest.get('snippet', '')}"
            )
        else:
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
        "recipient": headers.get("to", "Unknown"),
        "cc": headers.get("cc", ""),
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
