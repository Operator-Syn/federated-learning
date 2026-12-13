#!/usr/bin/env python3
"""Fetch one Google Docs tab verbatim for a read-only citation audit.

Nothing is written to the document: this only calls ``documents.get`` with
``includeTabsContent=True`` on the authenticated (school) account and stores the
response byte-for-byte so downstream analysis sees the real paragraph objects,
including the ``textStyle.link.url`` that marks a live Zotero field.

Algorithm
---------
1. Build the Docs v4 client from the named Hermes token file.
2. Call ``documents.get`` with the given document id and tab content included.
3. Write the JSON response to the given output path and exit non-zero on any
   failure, so a failed fetch never looks like an empty document.

Usage: python fetch_doc.py DOC_ID OUT_PATH [--account TOKEN_SUFFIX]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERMES_HOME = Path.home() / ".hermes"


def credentials(account: str):
    """Return OAuth credentials for the named account alias."""
    from google.oauth2.credentials import Credentials

    name = "google_token.json" if account == "default" else f"google_token.{account}.json"
    return Credentials.from_authorized_user_file(str(HERMES_HOME / name))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_id")
    parser.add_argument("out_path", type=Path)
    parser.add_argument("--account", default="school")
    args = parser.parse_args()

    from googleapiclient.discovery import build

    service = build("docs", "v1", credentials=credentials(args.account), cache_discovery=False)
    document = service.documents().get(documentId=args.doc_id, includeTabsContent=True).execute()
    args.out_path.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"fetched {document.get('title')!r} "
        f"revision {document.get('revisionId')} -> {args.out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
