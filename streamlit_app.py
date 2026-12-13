import json
import uuid
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DocPilot AI",
    page_icon="🤖",
    layout="centered"
)

DEFAULT_WELCOME = [
    {
        "role": "assistant",
        "content": "Hello! Main **DocPilot AI** hoon. Mujhse apne documents ke baare me poochein, email draft karwayein, ya support ticket banayein.",
        "sources": []
    }
]

if "session_id" not in st.session_state:
    st.session_state.session_id = f"user_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = list(DEFAULT_WELCOME)

# Helper API fetchers
def fetch_all_sessions():
    try:
        res = requests.get(f"{API_BASE_URL}/sessions", timeout=5)
        if res.status_code == 200:
            return res.json().get("sessions", [])
    except Exception:
        pass
    return []

def load_old_session(sid: str):
    try:
        res = requests.get(f"{API_BASE_URL}/sessions/{sid}", timeout=5)
        if res.status_code == 200:
            msgs = res.json().get("messages", [])
            st.session_state.session_id = sid
            st.session_state.messages = msgs if msgs else list(DEFAULT_WELCOME)
    except Exception as e:
        st.error(f"Could not load session: {e}")

# --- SIDEBAR (ChatGPT-Style History + Upload + Tickets) ---
with st.sidebar:
    st.title("DocPilot AI")
    st.caption("Enterprise Knowledge & Action Assistant")

    if st.button("+ New Chat", use_container_width=True, type="primary"):
        st.session_state.session_id = f"user_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = list(DEFAULT_WELCOME)
        st.rerun()

    st.divider()

    # Recent Chats List (Click to Resume)
    st.markdown("**Recent Chats**")
    sessions = fetch_all_sessions()
    if not sessions:
        st.caption("No saved chats yet.")
    else:
        for s in sessions:
            sid = s["session_id"]
            title = s["title"]
            is_active = (sid == st.session_state.session_id)
            label = f"💬 {title}" if is_active else title

            col1, col2 = st.columns([5, 1])
            with col1:
                if st.button(label, key=f"open_{sid}", use_container_width=True):
                    load_old_session(sid)
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_{sid}"):
                    requests.delete(f"{API_BASE_URL}/sessions/{sid}", timeout=5)
                    if is_active:
                        st.session_state.session_id = f"user_{uuid.uuid4().hex[:8]}"
                        st.session_state.messages = list(DEFAULT_WELCOME)
                    st.rerun()

    st.divider()

    # Upload Knowledge PDF
    with st.expander("📄 Knowledge Base & Upload", expanded=False):
        try:
            docs_res = requests.get(f"{API_BASE_URL}/documents", timeout=5)
            if docs_res.status_code == 200:
                docs_list = docs_res.json().get("documents", [])
                if docs_list:
                    st.caption("Indexed Files:")
                    for d in docs_list:
                        st.markdown(f"- `{d}`")
        except Exception:
            pass

        uploaded_file = st.file_uploader("Add PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded_file is not None:
            if st.button("Upload & Index", use_container_width=True):
                with st.spinner("Indexing..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    res = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=120)
                    if res.status_code == 200:
                        data = res.json()
                        st.success(f"Indexed ({data['chunks_created']} chunks)")
                        st.rerun()

    # Raised Tickets Viewer
    with st.expander("🎫 Raised Support Tickets", expanded=False):
        try:
            t_res = requests.get(f"{API_BASE_URL}/tickets", timeout=5)
            if t_res.status_code == 200:
                tickets = t_res.json().get("tickets", [])
                if not tickets:
                    st.caption("No tickets raised yet.")
                for t in tickets[:5]:
                    st.markdown(f"**{t['ticket_id']}** ({t['department']}) — `{t['status']}`\n\n_{t['summary']}_")
                    st.divider()
        except Exception:
            pass

# --- MAIN CHAT AREA ---
st.subheader("DocPilot AI")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"Sources: {', '.join(msg['sources'])}")

if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_text = st.empty()
        status_text.caption("Thinking...")
        sources_holder = []

        def stream_response():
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
                            etype = payload.get("type")

                            if etype == "status":
                                status_text.caption(payload["content"])
                            elif etype == "token":
                                status_text.empty()
                                yield payload["content"]
                            elif etype == "sources":
                                sources_holder.extend(payload["content"])
                            elif etype == "done":
                                status_text.empty()
            except Exception as e:
                status_text.empty()
                yield f"Connection Error: {e}"

        full_response = st.write_stream(stream_response())

        if sources_holder:
            st.caption(f"Sources: {', '.join(sources_holder)}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources_holder
        })
        st.rerun()
