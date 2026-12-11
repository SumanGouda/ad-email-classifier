from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from config.config import GMAIL_CREDENTIALS_PATH, GMAIL_SCOPES, GMAIL_TOKEN_PATH


def get_gmail_service():
    token = Path(GMAIL_TOKEN_PATH)
    creds = Credentials.from_authorized_user_file(token, GMAIL_SCOPES) if token.exists() else None

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:  # e.g. the 7-day testing expiry
            creds = None

    if not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(GMAIL_CREDENTIALS_PATH, GMAIL_SCOPES)
        creds = flow.run_local_server(port=0)

    token.write_text(creds.to_json())
    return build("gmail", "v1", credentials=creds)


if __name__ == "__main__":
    profile = get_gmail_service().users().getProfile(userId="me").execute()
    print(profile["emailAddress"], profile["messagesTotal"])
