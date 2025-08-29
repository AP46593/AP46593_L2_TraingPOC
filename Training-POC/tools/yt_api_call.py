# tools/yt_api_call.py
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from langchain.tools import tool
from helpers.yt_url_id import extract_video_id
from tools.chunk_and_index import chunk_and_index
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound, CouldNotRetrieveTranscript
TRANSCRIPT_DIR = Path(__file__).resolve().parent.parent / "transcripts"
TRANSCRIPT_DIR.mkdir(exist_ok=True)


@tool
def fetch_youtube_transcript(url: str) -> str:
    """
    Fetch a YouTube transcript (any language), save it to ./transcripts,
    index it via chunk_and_index, and return the file path.
    Raises RuntimeError if no transcript is available.
    """
    
    video_id = extract_video_id(url)
    yt = YouTubeTranscriptApi()

    # try all known APIs in one call
    try:
        # this will pick up any available transcript, auto or manual, english or not
        fetched = yt.fetch(video_id, 
            languages=["en", "en-US", "en-GB", "*"]
        )  # wildcard means “any language”
        raw = fetched.to_raw_data()
    except (TranscriptsDisabled, NoTranscriptFound, CouldNotRetrieveTranscript, IndexError):
        raise RuntimeError("No transcript available for this video.")

    if not raw:
        raise RuntimeError("Transcript track was empty.")

    # flatten, save, index as before...
    plain = "\n".join(f"{c['start']:07.2f}\t{c['text'].replace(chr(10),' ')}" for c in raw)
    out = TRANSCRIPT_DIR / f"{video_id}_{datetime.utcnow():%Y%m%dT%H%M%SZ}.txt"
    out.write_text(plain, encoding="utf-8")
    chunk_and_index(str(out))
    return str(out)
