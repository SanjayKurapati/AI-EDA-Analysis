"""Streamlit entry point. Run: streamlit run app.py"""
import os
import hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
from config import GENAI_API_KEY
from services.api_clients import get_llm, get_embedding_client
from agents.rag_builder import DynamicRAGBuilderAgent
from analytics.schema import analyze_schema, parse_schema
from analytics.eda import build_eda_summary
from analytics.reports import generate_report, save_report_as_pdf
from analytics.visualizations import build_visual_plan
from rag.retrieval import build_rag_context
from services.chat import chat

st.set_page_config(
    page_title="AI Data Analyst Pro",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Preserve the original interface and stylesheet.
css = (Path(__file__).resolve().parent / "ui" / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

st.markdown('<div class="hero-title">AI Data Analyst</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload one CSV and ask questions about your data.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### AI Data Analyst")
    st.caption("Your private data workspace")
    st.markdown("---")
    file = st.file_uploader("Upload CSV", type=["csv"])
    st.markdown("---")
    if file:
        st.caption(f"Loaded: {file.name}")
        st.caption("RAG: dataset knowledge enabled")
    else:
        st.caption("Upload a CSV to begin")

# =========================
# =========================
# MAIN APP — RAW DATA ONLY
# =========================
if file:
    if not GENAI_API_KEY:
        st.error("GENAI_API_KEY is missing. Add it to the .env file and restart.")
        st.stop()
    try:
        raw_bytes = file.getvalue()
        file_key = hashlib.md5(raw_bytes).hexdigest()
        df = pd.read_csv(__import__("io").BytesIO(raw_bytes))
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")
        st.stop()

    if df.empty or len(df.columns) == 0:
        st.warning("The uploaded CSV does not contain usable data.")
        st.stop()

    # Reset analysis state for a new upload. No cleaned dataframe is created.
    if st.session_state.get("file_key") != file_key:
        for key in ["schema", "file_key", "rag_index", "rag_chunks", "rag_index_key", "rag_agent_state",
                    "visual_plan", "visual_plan_key", "report", "report_key", "chat_history"]:
            st.session_state.pop(key, None)
        st.session_state.file_key = file_key
        st.session_state.file_name = file.name

        with st.spinner("🧠 Analyzing the uploaded dataset..."):
            schema_text = analyze_schema(df)
            st.session_state.schema = parse_schema(schema_text)

    schema = st.session_state.get("schema", {})
    embedder = get_embedding_client()

    # =========================
    # RAG INDEX — UPLOADED CSV ONLY
    # =========================
    if st.session_state.get("rag_index_key") != file_key:
        with st.spinner("🔗 Building RAG knowledge from the uploaded CSV..."):
            agent = DynamicRAGBuilderAgent(df, schema, get_llm(), embedder)
            rag_index_new, rag_chunks_new, agent_state = agent.build()
            st.session_state.rag_agent_state = agent_state

        st.session_state.rag_index = rag_index_new
        st.session_state.rag_chunks = rag_chunks_new
        st.session_state.rag_index_key = file_key

    rag_index = st.session_state.get("rag_index")
    rag_chunks = st.session_state.get("rag_chunks", [])

    # =========================
    # THREE SIMPLE WORKSPACES
    # =========================
    tab1, tab2, tab3 = st.tabs(["EDA Report", "Visualizations", "AI Chat"])

    # =========================
    # TAB 1 — EDA REPORT
    # =========================
    with tab1:
        st.markdown('<div class="section-header">EDA Report</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="banner banner-info">📊 Analysis is based directly on the uploaded CSV. No cleaning or transformation is applied.</div>',
            unsafe_allow_html=True
        )

        summary = build_eda_summary(df, schema)
        report_key = file_key
        if st.session_state.get("report_key") != report_key:
            rag_context = ""
            if rag_index is not None and rag_chunks and embedder:
                try:
                    rag_context = build_rag_context(
                        "overall EDA findings, data quality, important metrics, relationships, trends and cleaning suggestions",
                        rag_index, rag_chunks, embedder, top_k=10
                    )
                except Exception:
                    rag_context = ""
            elif rag_chunks:
                rag_context = "\n\n---\n".join(rag_chunks[:10])

            with st.spinner("✍️ Generating evidence-based EDA report..."):
                st.session_state.report = generate_report(summary, rag_context)
                st.session_state.report_key = report_key

        if st.session_state.get("report"):
            st.markdown(st.session_state.report)
            pdf_path = os.path.join(
                st.session_state.get("report_pdf_dir", os.path.join(os.getcwd(), ".eda_reports")),
                "EDA_Report.pdf"
            )
            os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
            try:
                save_report_as_pdf(st.session_state.report, pdf_path)
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        "⬇️ Download EDA Report (PDF)",
                        pdf_file.read(),
                        file_name="EDA_Report.pdf",
                        mime="application/pdf"
                    )
            except Exception as pdf_error:
                st.error(f"Could not create the PDF report: {pdf_error}")

        with st.expander("Dataset profile", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Rows", len(df))
            p2.metric("Columns", len(df.columns))
            p3.metric("Missing values", int(df.isnull().sum().sum()))
            p4.metric("Duplicate rows", int(df.duplicated().sum()))
            st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values}), use_container_width=True)

    # =========================
    # TAB 2 — VISUALIZATIONS
    # =========================
    with tab2:
        st.markdown('<div class="section-header">Data Visualizations</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="banner banner-info">🎯 Only visuals supported by the uploaded data are shown. Empty or speculative charts are skipped.</div>',
            unsafe_allow_html=True
        )

        visual_key = file_key
        if st.session_state.get("visual_plan_key") != visual_key:
            with st.spinner("🧠 Selecting the most useful visuals from the dataset..."):
                st.session_state.visual_plan = build_visual_plan(
                    df, schema, rag_index=rag_index, rag_chunks=rag_chunks, embedder=embedder
                )
                st.session_state.visual_plan_key = visual_key

        visual_plan = st.session_state.get("visual_plan", [])
        if not visual_plan:
            st.info("No analytical visualization is appropriate for this dataset.")
        else:
            for i in range(0, len(visual_plan), 2):
                cols = st.columns(2)
                for j, spec in enumerate(visual_plan[i:i+2]):
                    with cols[j]:
                        fig = spec.get("_fig")
                        if fig is not None:
                            st.plotly_chart(fig, use_container_width=True, key=f"eda_visual_{i+j}")
                            reason = spec.get("reason", "")
                            if reason:
                                st.caption(f"💡 {reason}")

        with st.expander("Uploaded data preview", expanded=False):
            st.dataframe(df.head(50), use_container_width=True, height=420)

    # =========================
    # TAB 3 — AI CHAT
    # =========================
    with tab3:
        st.markdown('<div class="section-header">AI Chat</div>', unsafe_allow_html=True)
        chunk_count = len(rag_chunks)
        if rag_index is not None:
            st.markdown(
                f'<div class="banner banner-success">🔗 RAG active — {chunk_count} dataset knowledge chunks indexed</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="banner banner-info">💬 Dataset chat is active. Semantic RAG is unavailable, so the AI uses the uploaded CSV profile directly.</div>',
                unsafe_allow_html=True
            )

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for idx, msg in enumerate(st.session_state.chat_history):
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-label">You</div><div class="chat-user">{msg["content"]}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="chat-label">AI Analyst</div><div class="chat-ai">{msg["content"]}</div>',
                    unsafe_allow_html=True
                )
                if msg.get("fig") is not None:
                    st.plotly_chart(msg["fig"], use_container_width=True, key=f"chat_fig_{idx}")

        with st.form("chat_form", clear_on_submit=True):
            q = st.text_input(
                "Ask about your data",
                label_visibility="collapsed",
                placeholder="Ask about trends, correlations, outliers, or request a chart..."
            )
            submitted = st.form_submit_button("Send →")

        quick = st.columns(3)
        quick_questions = ["What are the key insights?", "Show a useful visualization", "Are there any cleaning suggestions?"]
        for col, prompt_text in zip(quick, quick_questions):
            with col:
                if st.button(prompt_text, key=f"quick_{prompt_text}"):
                    q = prompt_text
                    submitted = True

        if submitted and q:
            st.session_state.chat_history.append({"role":"user", "content":q})
            with st.spinner("🔍 Retrieving dataset context..."):
                response, fig = chat(
                    df, q, st.session_state.chat_history,
                    rag_index=rag_index, rag_chunks=rag_chunks, embedder=embedder
                )
            st.session_state.chat_history.append({"role":"assistant", "content":response, "fig":fig})
            st.rerun()

        if st.session_state.chat_history and st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

else:
    st.markdown("""
    <div style="text-align:center; padding:100px 20px;">
        <div style="font-size:4rem; margin-bottom:16px">📂</div>
        <div style="font-size:1.4rem; color:#e2e8f0; margin-bottom:8px">Upload a CSV to begin</div>
        <div style="color:#a0a0a0; font-size:.95rem; max-width:500px; margin:0 auto">
            The AI will analyze the uploaded data, suggest any cleaning that may be needed,
            generate an EDA report, create only useful visualizations, and answer questions through RAG chat.
        </div>
    </div>
    """, unsafe_allow_html=True)
