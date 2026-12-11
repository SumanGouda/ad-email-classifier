import base64
from bs4 import BeautifulSoup


def _walk(part):
    yield part
    for child in part.get("parts", []):
        yield from _walk(child)


def _decode(data):
    return base64.urlsafe_b64decode(data + "===").decode("utf-8", errors="replace")


def _html_to_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ")


def _get_body(payload):
    found = {"text/plain": [], "text/html": []}
    for part in _walk(payload):
        data = part.get("body", {}).get("data")
        mime = part.get("mimeType")
        if data and mime in found and not part.get("filename"):  # skip attachments
            found[mime].append(_decode(data))

    body = " ".join(found["text/plain"]).strip() or _html_to_text(" ".join(found["text/html"]))
    return " ".join(body.split())


def parse_email(message):
    payload = message["payload"]
    headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
    subject = headers.get("subject", "")
    body = _get_body(payload)
    return {
        "id": message["id"],
        "sender": headers.get("from", ""),
        "subject": subject,
        "date": headers.get("date", ""),
        "labels": message.get("labelIds", []),
        "body": body,
        "text": f"{subject} {body}".strip(),
    }
