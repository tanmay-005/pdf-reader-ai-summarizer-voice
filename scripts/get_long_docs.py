"""
Download the long-document test set listed in eval/long_documents.json into
data_long/ (git-ignored), check each file's SHA-256, then make the summary
spreadsheet with scripts/make_long_xlsx.py.

  - A file that is already there with the right SHA-256 is skipped.
  - A different SHA-256 is reported, not hidden: the source changed (the
    exoplanet table grows; a site may re-render a page), so the answer key
    may need a check. The file is kept, so the test can still run.

Usage:  python scripts/get_long_docs.py
"""

import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

MANIFEST = Path("eval/long_documents.json")
USER_AGENT = "Mozilla/5.0 (RAG long-document test set)"   # some sites refuse Python's default agent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url, path):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
    path.write_bytes(data)
    return len(data)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    folder = Path(manifest["folder"])
    folder.mkdir(exist_ok=True)
    changed = failed = 0
    for doc in manifest["documents"]:
        if not doc.get("url"):
            continue                                    # made by a script, below
        path = folder / doc["file"]
        if path.exists() and sha256(path) == doc["sha256"]:
            print(f"  ok        {doc['file']}")
            continue
        try:
            size = download(doc["url"], path)
        except Exception as e:
            failed += 1
            print(f"  FAILED    {doc['file']}: {e}")
            continue
        if sha256(path) == doc["sha256"]:
            print(f"  got       {doc['file']} ({size / 1e6:.1f} MB)")
        else:
            changed += 1
            print(f"  CHANGED   {doc['file']} ({size / 1e6:.1f} MB): not the bytes the answer key was written on")
    sys.stdout.flush()                                  # keep our lines before the script's output
    subprocess.run([sys.executable, "scripts/make_long_xlsx.py"], check=True)
    if changed or failed:
        print(f"\n{changed} changed, {failed} failed. Scores may differ from the saved results.")


if __name__ == "__main__":
    main()
