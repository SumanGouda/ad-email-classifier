import base64
from utils.email_parse_helper import parse_email


def test_html_only_email():
    data = base64.urlsafe_b64encode(b"<style>p{}</style><p>Big <b>sale</b></p>").decode()
    message = {"id": "1", "payload": {"mimeType": "text/html", "body": {"data": data}}}

    assert parse_email(message)["text"] == "Big sale"
