from itertools import islice

from config.config import FETCH_CHUNK_SIZE, GMAIL_QUERY, MAX_EMAILS
from utils.email_parse_helper import parse_email
from utils.gmail_auth_helper import get_gmail_service


def list_email_ids(service):
    messages = service.users().messages()
    request = messages.list(userId="me", q=GMAIL_QUERY, maxResults=500)
    while request is not None:
        response = request.execute(num_retries=5)  # backs off if rate limited
        for message in response.get("messages", []):
            yield message["id"]
        request = messages.list_next(request, response)


def fetch_emails(service, limit=MAX_EMAILS):
    messages = service.users().messages()
    ids = islice(list_email_ids(service), limit)
    while chunk := list(islice(ids, FETCH_CHUNK_SIZE)):
        yield [
            parse_email(messages.get(userId="me", id=i, format="full").execute(num_retries=5))
            for i in chunk
        ]


if __name__ == "__main__":
    for chunk in fetch_emails(get_gmail_service()):
        for email in chunk:
            print(f"{email['sender'][:30]:30} | {email['subject'][:50]:50} | {len(email['body'].split())} words")
