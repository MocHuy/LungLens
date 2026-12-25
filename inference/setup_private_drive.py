"""Explicit one-time setup for the same scoped OAuth app used by LungLens.

This script must be run by the owner after choosing a dedicated Desktop OAuth
client. It is never called by the web server or test suite.
"""
import argparse
import os
from pathlib import Path
from drive_transport import DriveTransport,DRIVE_FILE_SCOPE,FOLDER_MIME

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def outside_repo(path):
    path=Path(path).expanduser()
    if not path.is_absolute(): raise ValueError("Dùng đường dẫn tuyệt đối.")
    path=path.resolve()
    if ROOT.resolve() in path.parents or path==ROOT.resolve():
        raise ValueError("OAuth file phải nằm ngoài repo.")
    return path

def create_or_find_root(service,upload,download):
    # List only app-visible files in My Drive root; never claim a folder from another app.
    query="'root' in parents and trashed = false and name = 'LungLens-Inference' and appProperties has { key='lunglens' and value='private-root-v1' }"
    records=[];token=None
    while True:
        args=dict(q=query,fields="nextPageToken,files(id,name)",pageSize=100)
        if token: args["pageToken"]=token
        page=service.files().list(**args).execute(num_retries=3)
        records.extend(page.get("files",[]));token=page.get("nextPageToken")
        if not token: break
    if len(records)>1: raise ValueError("Có nhiều private root cùng marker. Không tự chọn.")
    if records: root_id=records[0]["id"]
    else:
        root_id=service.files().create(body={"name":"LungLens-Inference","mimeType":FOLDER_MIME,
                "appProperties":{"lunglens":"private-root-v1"}},fields="id").execute(num_retries=0)["id"]
    DriveTransport(service,upload,download,root_id).assert_root()
    return root_id

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oauth-file",required=True,help="Absolute path outside repository for scope-limited authorized user JSON")
    p.add_argument("--client-secrets",help="Dedicated Desktop OAuth client JSON, required only for new grant")
    p.add_argument("--create-private-root",action="store_true",help="Explicitly authorize creation/verification of private app root")
    a=p.parse_args()
    if not a.create_private_root: p.error("Cần xác nhận --create-private-root.")
    oauth_path=outside_repo(a.oauth_file)
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload,MediaIoBaseDownload
    if oauth_path.exists():
        if not oauth_path.is_file() or oauth_path.stat().st_mode & 0o077:
            raise ValueError("OAuth file cần quyền 600.")
        creds=Credentials.from_authorized_user_file(str(oauth_path))
    else:
        if not a.client_secrets: p.error("Cần --client-secrets cho OAuth Desktop riêng.")
        client=outside_repo(a.client_secrets)
        if not client.is_file(): raise ValueError("Client credentials không tồn tại.")
        from google_auth_oauthlib.flow import InstalledAppFlow
        flow=InstalledAppFlow.from_client_secrets_file(str(client),[DRIVE_FILE_SCOPE])
        creds=flow.run_local_server(port=0,prompt="consent",authorization_prompt_message="Google Drive consent opened in browser.")
        if set(creds.scopes or [])!={DRIVE_FILE_SCOPE} or not creds.refresh_token:
            raise ValueError("Không nhận được đúng drive.file scope/refresh grant.")
        oauth_path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
        fd=os.open(oauth_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,"w") as stream: stream.write(creds.to_json())
    if set(creds.scopes or [])!={DRIVE_FILE_SCOPE}:
        raise ValueError("Chỉ chấp nhận đúng scope drive.file.")
    service=build("drive","v3",credentials=creds,cache_discovery=False)
    root_id=create_or_find_root(service,MediaFileUpload,MediaIoBaseDownload)
    print("Private folder verified: LungLens-Inference")
    print("LUNGLENS_CUSTOM_DRIVE_ROOT_ID="+root_id)
    print("No CT uploaded. Leave GPU/custom ACL verification flags disabled until tested.")

if __name__=="__main__":main()
