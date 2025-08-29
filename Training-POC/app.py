import shutil, gradio as gr
from pathlib import Path
from graph import compiled_graph
from tools.chunk_and_index import chunk_and_index
from tools.list_reference_docs import list_reference_docs

UPLOAD_DIR = Path("user_files")
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED = {".txt", ".pdf", ".docx"}

# --------------- helper ----------------------------------------------
def shared_handle(message: str,
                  files: list[str] | None,
                  history: list[dict],
                  session_id: str):
    files = files or []
    msg_lower = message.lower()

    # Always record the user’s message first
    history.append({"role": "user", "content": message})

    # 1️⃣ LIST REFERENCE DOCS
    if any(k in msg_lower for k in ["what", "which", "list"]) \
       and any(k in msg_lower for k in ["file", "docs", "transcript", "uploaded"]):
        listing = list_reference_docs("")  
        history.append({"role": "assistant", "content": listing})
        return history, "", gr.update(value=[])

    # 2️⃣ PROCESS ATTACHED FILES
    if files:
        accepted, rejected = 0, []
        for path in files:
            ext  = Path(path).suffix.lower()
            name = Path(path).name
            if ext not in ALLOWED:
                rejected.append(name)
                continue
            dest = UPLOAD_DIR / name
            shutil.copy(path, dest)
            chunk_and_index(str(dest))
            accepted += 1

        history.append({
            "role": "assistant",
            "content": f"✅ Uploaded & indexed {accepted} file(s)."
        })
        if rejected:
            history.append({
                "role": "assistant",
                "content": "⚠️ Unsupported file(s): " + ", ".join(rejected)
            })
        return history, "", gr.update(value=[])

    # 3️⃣ “MEANT TO UPLOAD” WITHOUT FILES
    if any(k in msg_lower for k in ["upload", "attach", "file"]) and not files:
        history.append({
            "role": "assistant",
            "content": "It looks like you meant to upload a file—please select the file and press Send again."
        })
        return history, "", gr.update(value=[])

    # 4️⃣ EVERYTHING ELSE → CHAT/RAG/TRANSCRIPTS VIA GRAPH
    answer = compiled_graph.invoke(
        {"question": message, "session_id": session_id}
    )["answer"]
    history.append({"role": "assistant", "content": answer})
    return history, "", gr.update(value=[])

# ---------------- UI --------------------------------------------------
with gr.Blocks(title="Chat + Uploads (combined submit)") as demo:
    chatbot  = gr.Chatbot(type="messages", label="Assistant")
    state_id = gr.State("session-1")

    with gr.Row():
        txt   = gr.Textbox(placeholder="Type here …", scale=4)
        files = gr.Files(
            file_count="multiple",
            type="filepath",
            file_types=[".txt", ".pdf", ".docx"],
            scale=2,
        )
        send  = gr.Button("Send", scale=1)

    send.click(shared_handle,
               inputs=[txt, files, chatbot, state_id],
               outputs=[chatbot, txt, files])  # clears txt & files
    txt.submit(shared_handle,
               inputs=[txt, files, chatbot, state_id],
               outputs=[chatbot, txt, files])

if __name__ == "__main__":
    demo.launch()
