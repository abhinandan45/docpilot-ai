import json
import uuid
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DocPilot AI — Enterprise Assistant",
    page_icon="🤖",
    layout="wide"
)

if "session_id" not in st.session_state:
    st.session_state.session_id = f"user_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Main **DocPilot AI** hoon. Mujhse apne documents ke baare me poochein, email draft karwayein, calculation karwayein, ya support ticket banayein!",
            "sources": []
        }
    ]

with st.sidebar:
    st.title("DocPilot AI")
    st.caption("Guardrailed Multi-Agent RAG & Action Engine")
    st.divider()

    st.subheader("Upload Knowledge PDF")
    uploaded_file = st.file_uploader("Upload company policy or manual (.pdf)", type=["pdf"])
    
    if uploaded_file is not None:
        if st.button("Index Document", use_container_width=True):
            with st.spinner("Chunking & indexing into ChromaDB + BM25..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    res = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=120)
                    if res.status_code == 200:
                        data = res.json()
                        st.success(f"Indexed '{data['filename']}' ({data['chunks_created']} chunks)!")
                    else:
                        st.error(f"Upload failed: {res.text}")
                except Exception as e:
                    st.error(f"Backend connection error: {e}")

    st.divider()
    st.caption(f"Session ID: `{st.session_state.session_id}`")
    if st.button("New Chat Session", use_container_width=True):
        st.session_state.session_id = f"user_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

st.header("Enterprise Knowledge & Action Workspace")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"**Sources:** {', '.join(msg['sources'])}")

if prompt := st.chat_input("Apna sawal ya task likhein (e.g., Check leave policy & draft HR email)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.status("Initializing agent...", expanded=True)
        sources_holder = []

        def stream_from_fastapi():
            try:
                response = requests.post(
                    f"{API_BASE_URL}/chat/stream",
                    json={"session_id": st.session_state.session_id, "query": prompt},
                    stream=True,
                    timeout=120
                )
                for line in response.iter_lines():
                    if line:
                        decoded = line.decode("utf-8")
                        if decoded.startswith("data: "):
                            payload = json.loads(decoded[6:])
                            event_type = payload.get("type")

                            if event_type == "status":
                                status_placeholder.update(label=payload["content"], state="running")
                            elif event_type == "token":
                                status_placeholder.update(label="Generating response...", state="running")
                                yield payload["content"]
                            elif event_type == "sources":
                                sources_holder.extend(payload["content"])
                            elif event_type == "done":
                                status_placeholder.update(label="Completed", state="complete", expanded=False)
            except Exception as e:
                status_placeholder.update(label="Error", state="error")
                yield f"\n\nConnection Error: {str(e)}"

        full_response = st.write_stream(stream_from_fastapi())

        if sources_holder:
            st.caption(f"**Sources:** {', '.join(sources_holder)}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources_holder
        })
