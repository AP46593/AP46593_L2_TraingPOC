# tools/list_reference_docs.py
from pathlib import Path
from langchain.tools import tool

_BASE = Path(__file__).resolve().parent.parent
UPLOAD_DIR = _BASE / "user_files"
TRANSCRIPT_DIR = _BASE / "transcripts"

@tool
def list_reference_docs(_: str = "") -> str:
    """
    Return a newline-separated list of files present in
    ./user_files  and  ./transcripts.
    """
    def _fmt(folder: Path, title: str) -> str:
        files = sorted(p.name for p in folder.glob("*") if p.is_file())
        if not files:
            return f"**{title}:** _(none)_"
        joined = "\n".join(f"- {f}" for f in files)
        return f"**{title}:**\n{joined}"

    uploads = _fmt(UPLOAD_DIR, "Uploaded files")
    transcripts = _fmt(TRANSCRIPT_DIR, "Saved transcripts")
    return f"{uploads}\n\n{transcripts}"
