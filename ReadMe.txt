
--------------------------------------------------------------------------
Zip contains 3 simple application incrementally adding features.
--------------------------------------------------------------------------

1. Simple_Chatbot_with_memory.py
Just a single file app which runs a QnA chatbot ( using Llama3) with memory on CLI.

2. Document_Rag_with_QnA_Bot

- Implemented chunking using EMBED_MODEL = "nomic-embed-text" and FAISS.
- place files in the ref-docs\ location and run ingest.py
this will chunk and index the files in faiss_index\
- run chat.py : this reads the faiss index and will answers all questions from the ref-docs.
- added Gradio user interface 


3. Training-POC

- This is an application running using Gradio UI.
- You can run app.py to start the application.
- On front-end UI, you would be able to chat with Llama3 - as normal.
- you can ask AI to pull transcript from a Youtube URL - and the LLM will automatically fetch the full transcript, chunk and index it - and be able to answer questions from it with citations.
- you can upload files directly on the chat UI and ask llm to add it to its reference doc; and the uploaded docs will be automatically loads, chunks, indexs and will be able to answer question from it with citations.

- you can ask the LLM, what files has it already indexed - and it will show you the list of files loaded and indexed.

All uploaded and indexed files are included in the project.

Transcripts stored in transcripts\ location
Uploaded files stored in user_files\ location

sample youtube url used -
https://youtu.be/rwF-X5STYks?si=m-2rDSDdx2KgSeWt

--------------------------------------------------------------------------
