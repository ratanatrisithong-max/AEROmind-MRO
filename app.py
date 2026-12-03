"""AeroMind MRO (Initial Prototype) — Airbus A320 ATA 32 Landing Gear Decision Support App."""

from __future__ import annotations

import html
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv, set_key

import database
from rag_engine import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    REPAIR_CATEGORY_LIMITS,
    AeroMindRAGEngine,
)

ENV_FILE_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

st.set_page_config(
    page_title="AeroMind MRO — A320 ATA 32 Prototype",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.safety-banner {
    background-color: #7f1d1d;
    color: #fef2f2;
    border-left: 6px solid #f59e0b;
    padding: 0.75rem 1.1rem;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.92rem;
    margin-bottom: 0.85rem;
    letter-spacing: 0.01em;
}
.aircraft-status-banner {
    background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    border: 1px solid #334155;
    border-left: 5px solid #38bdf8;
    border-radius: 8px;
    padding: 0.85rem 1.2rem;
    margin-bottom: 1.0rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem 1.5rem;
}
.ac-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f8fafc;
}
.ac-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 1.4rem;
    font-size: 0.92rem;
    color: #cbd5e1;
}
.ac-pill {
    background-color: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #e0f2fe;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.85rem;
}
.mel-status-card {
    padding: 1.2rem 1.4rem;
    border-radius: 10px;
    margin-bottom: 1rem;
    border: 2px solid transparent;
}
.mel-go {
    background-color: #dcfce7;
    border-color: #16a34a;
    color: #14532d;
}
.mel-go-if {
    background-color: #fef3c7;
    border-color: #d97706;
    color: #78350f;
}
.mel-no-go {
    background-color: #fee2e2;
    border-color: #dc2626;
    color: #7f1d1d;
}
.mel-unknown {
    background-color: #f1f5f9;
    border-color: #64748b;
    color: #1e293b;
}
.mel-status-badge {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    margin-bottom: 0.25rem;
}
.mel-proc-box {
    background-color: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 8px;
    padding: 1rem 1.1rem;
    height: 100%;
}
.citation-box {
    background-color: rgba(59, 130, 246, 0.08);
    border-left: 4px solid #2563eb;
    padding: 0.75rem 1rem;
    border-radius: 6px;
    margin-top: 0.75rem;
}
</style>
"""

MEL_CATEGORY_DAYS: dict[str, int] = {
    "B": 3,
    "C": 10,
    "D": 120,
}


@st.cache_resource
def get_rag_engine() -> AeroMindRAGEngine:
    """Initialize a singleton local ChromaDB + Gemini RAG engine."""
    return AeroMindRAGEngine()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def load_default_api_key() -> tuple[str, str]:
    """Load GEMINI_API_KEY from Streamlit Cloud secrets first, then fall back to .env / env vars."""
    try:
        secret_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        if secret_key:
            return secret_key, "Streamlit Secrets"
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, ".env"

    return "", ""


def calculate_mel_expiry_utc(
    repair_category: str,
    status: str,
    discovery_utc: datetime | None = None,
) -> tuple[str, str]:
    """Calculate MEL Repair Expiration Date (UTC), excluding the day of discovery."""
    now_utc = discovery_utc or _utc_now()
    cat = (repair_category or "N/A").strip().upper()
    norm_status = (status or "").strip().upper()

    if norm_status in ("NO-GO", "INSUFFICIENT_DATA") or cat == "N/A":
        return "N/A", "No dispatch deferral period applicable."

    if cat == "A":
        return "Per MEL Remarks", "Category A interval specified in MEL Remarks/Exceptions column."

    if cat in MEL_CATEGORY_DAYS:
        days = MEL_CATEGORY_DAYS[cat]
        expiry_date = (now_utc + timedelta(days=days)).strftime("%Y-%m-%d")
        return (
            f"{expiry_date} 23:59 UTC",
            f"Cat {cat}: +{days} calendar days from {now_utc.strftime('%Y-%m-%d')} UTC (excluding day of discovery).",
        )

    return "N/A", "Unrecognized repair category."


def build_maintenance_job_card(
    query: str,
    answer: str,
    sources: list[dict[str, Any]],
    aircraft_status: dict[str, Any],
    timestamp_utc: str,
    card_seq: int,
) -> str:
    """Format an AI troubleshooting response into a printable/copyable Maintenance Work Order."""
    date_code = timestamp_utc[:10].replace("-", "")
    wo_id = f"WO-{aircraft_status['registration']}-{date_code}-{card_seq:03d}"

    unique_refs: list[str] = []
    for src in sources:
        ref = f"{src['doc_type']} | {src['filename']} | Page {src['page_number']}"
        if ref not in unique_refs:
            unique_refs.append(ref)
    refs_block = "\n".join(f"  - {r}" for r in unique_refs) if unique_refs else "  - None cited"

    return (
        "====================================================================\n"
        "              AEROMIND MRO — MAINTENANCE WORK ORDER / JOB CARD      \n"
        "====================================================================\n"
        f"Work Order No. : {wo_id}\n"
        f"Aircraft Type  : {aircraft_status['aircraft_model']}\n"
        f"Aircraft Reg   : {aircraft_status['registration']}\n"
        f"System / ATA   : ATA 32 & ATA 70 — Aircraft Systems\n"
        f"Fleet TSN/CSN  : {aircraft_status['total_fh']:,.1f} FH / {int(aircraft_status['total_fc']):,} FC\n"
        f"Date / UTC Time: {timestamp_utc}\n"
        "--------------------------------------------------------------------\n"
        "REPORTED DEFECT / ECAM WARNING:\n"
        f"  {query}\n"
        "--------------------------------------------------------------------\n"
        "GROUNDED TROUBLESHOOTING & ISOLATION ACTIONS:\n"
        f"{answer}\n"
        "--------------------------------------------------------------------\n"
        "SOURCE MANUAL REFERENCES:\n"
        f"{refs_block}\n"
        "--------------------------------------------------------------------\n"
        "CERTIFICATION & RELEASE SIGN-OFF (VERIFY AGAINST CERTIFIED AMM/FIM):\n"
        "  [ ] Tools & Test Equipment Calibrated / Accounted For\n"
        "  [ ] Operational / Functional Test Completed Satisfactorily\n"
        "\n"
        "  AME Name       : _____________________________\n"
        "  License / Stamp: _____________________________\n"
        "  AME Signature  : _____________________________\n"
        "  Date / UTC Time: _____________________________\n"
        "====================================================================\n"
    )


def build_tech_log_deferral_entry(
    component: str,
    flight_condition: str,
    decision: dict[str, Any],
    aircraft_status: dict[str, Any],
    discovery_utc: datetime,
) -> str:
    """Format an MEL evaluation into a copyable Aircraft Tech Log Deferral Entry."""
    status = decision.get("status", "INSUFFICIENT_DATA")
    mel_item = decision.get("mel_item_number", "Not found")
    repair_cat = decision.get("repair_category", "N/A")
    expiry_str, _ = calculate_mel_expiry_utc(repair_cat, status, discovery_utc=discovery_utc)
    m_procs = decision.get("maintenance_procedures", []) or []
    o_procs = decision.get("operational_procedures", []) or []
    citations = decision.get("citations", []) or []

    m_text = "; ".join(m_procs) if m_procs else "None required per retrieved MEL."
    o_text = "; ".join(o_procs) if o_procs else "None required per retrieved MEL."
    cite_text = "; ".join(citations) if citations else "Verify MEL item & page."

    return (
        "AIRCRAFT TECHNICAL LOG (ATL) — MEL DEFERRED DEFECT ENTRY\n"
        "--------------------------------------------------------\n"
        f"Aircraft / Reg : {aircraft_status['aircraft_model']} / {aircraft_status['registration']}\n"
        f"Discovery UTC  : {discovery_utc.strftime('%Y-%m-%d %H:%M UTC')}\n"
        f"Fleet TSN/CSN  : {aircraft_status['total_fh']:,.1f} FH / {int(aircraft_status['total_fc']):,} FC\n"
        f"Defect / System: {component} (Condition: {flight_condition})\n"
        f"Dispatch Status: {status}\n"
        f"MEL Reference  : Item {mel_item} | Category {repair_cat}\n"
        f"Repair Expiry  : {expiry_str}\n"
        f"(M) Maint Done : {m_text}\n"
        f"(O) Ops Limits : {o_text}\n"
        f"Manual Citation: {cite_text}\n"
        "Certifying AME : ___________________  PIC Ack: ___________________"
    )


def render_safety_banner() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="safety-banner">'
        "⚠️ PROTOTYPE DECISION SUPPORT ONLY — Not approved for operational aircraft release. "
        "Always verify with certified Airbus AMM/MEL."
        "</div>",
        unsafe_allow_html=True,
    )


def render_aircraft_status_banner(aircraft_status: dict[str, Any]) -> None:
    """Render live Aircraft Status Banner above the tabs synced from SQLite."""
    model = html.escape(str(aircraft_status["aircraft_model"]))
    reg = html.escape(str(aircraft_status["registration"]))
    total_fh = float(aircraft_status["total_fh"])
    total_fc = int(aircraft_status["total_fc"])

    st.markdown(
        f"""
        <div class="aircraft-status-banner">
            <div class="ac-title">✈️ Aircraft: {model} (Reg: {reg})</div>
            <div class="ac-metrics">
                <span class="ac-pill">Fleet Hours: {total_fh:,.1f} FH</span>
                <span class="ac-pill">Fleet Cycles: {total_fc:,} FC</span>
                <span class="ac-pill">ATA 32 &amp; ATA 70 • Aircraft Systems</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_excerpts(sources: list[dict[str, Any]], label: str = "View Source Excerpts") -> None:
    """Render retrieved raw text chunks inside a collapsible expander for auditability."""
    with st.expander(f"{label} ({len(sources)})", expanded=False):
        if not sources:
            st.info("No source excerpts were retrieved for this response.")
            return
        for idx, chunk in enumerate(sources, start=1):
            st.markdown(
                f"**Excerpt {idx}** — `{chunk['filename']}` | "
                f"Type: `{chunk['doc_type']}` | Page: `{chunk['page_number']}` | "
                f"Similarity: `{chunk['similarity']:.3f}`"
            )
            st.code(chunk["text"], language=None)
            if idx < len(sources):
                st.divider()


def render_sidebar(engine: AeroMindRAGEngine, aircraft_status: dict[str, Any]) -> str:
    """Render sidebar configuration with .env persistence + manual override and return active API key."""
    with st.sidebar:
        st.title("✈️ AeroMind MRO")
        st.caption("Initial Prototype • Line Maintenance Decision Support")
        st.divider()

        st.subheader("API Configuration")
        default_key, key_source = load_default_api_key()
        if "gemini_api_key_input" not in st.session_state:
            st.session_state["gemini_api_key_input"] = default_key

        api_key = st.text_input(
            "Gemini API Key",
            key="gemini_api_key_input",
            type="password",
            placeholder="AIza...",
            help=(
                f"Auto-loaded from Streamlit Secrets or local .env (override anytime). "
                f"Uses {EMBEDDING_MODEL} & {GENERATION_MODEL} with automatic model fallback."
            ),
        )
        cleaned_key = api_key.strip()
        if cleaned_key:
            if default_key and cleaned_key == default_key:
                st.success(f"Loaded from {key_source} (override allowed)", icon="✅")
            else:
                st.success("Gemini API Key active (manual override)", icon="✅")
                if st.button("💾 Save Key to .env", width="stretch"):
                    try:
                        if not ENV_FILE_PATH.exists():
                            ENV_FILE_PATH.write_text("", encoding="utf-8")
                        set_key(str(ENV_FILE_PATH), "GEMINI_API_KEY", cleaned_key)
                        os.environ["GEMINI_API_KEY"] = cleaned_key
                        st.success("Saved GEMINI_API_KEY to local `.env`.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not write `.env`: {exc}")
        else:
            st.warning("Configure `GEMINI_API_KEY` in Streamlit Secrets, `.env`, or enter it above.", icon="🔑")

        st.divider()
        st.subheader("Aircraft & System Scope")
        st.selectbox(
            "Aircraft Type",
            options=[f"{aircraft_status['aircraft_model']} ({aircraft_status['registration']})"],
            index=0,
            disabled=True,
        )
        st.selectbox("ATA Chapter / System", options=["ATA 32 & ATA 70 • Aircraft Systems"], index=0, disabled=True)
        active_llm_model = engine.active_generation_model or GENERATION_MODEL
        active_embed_model = engine.active_embedding_model or EMBEDDING_MODEL
        st.caption(
            f"Active LLM: `{active_llm_model}`  \n"
            f"Active Embeddings: `{active_embed_model}`  \n"
            f"Batch Size: `{EMBEDDING_BATCH_SIZE} chunks/req`"
        )

        st.divider()
        st.subheader("Local Knowledge Base")
        indexed_docs = engine.list_indexed_documents()
        amm_fim_chunks = sum(d["chunk_count"] for d in indexed_docs if d["doc_type"] in ("AMM", "FIM"))
        mel_chunks = sum(d["chunk_count"] for d in indexed_docs if d["doc_type"] == "MEL")

        c1, c2 = st.columns(2)
        c1.metric("AMM / FIM Chunks", amm_fim_chunks)
        c2.metric("MEL Chunks", mel_chunks)

        if st.button(
            "⚡ Load Sample A320 Data",
            type="secondary",
            width="stretch",
            help="Index built-in A320 AMM/FIM & MEL sample excerpts so all Quick-Fill demos work without local PDFs.",
        ):
            if not cleaned_key:
                st.error("Configure your Gemini API Key above before loading sample A320 data.")
            else:
                with st.spinner("Embedding built-in A320 AMM/FIM & MEL demo excerpts..."):
                    try:
                        demo_stats = engine.ingest_sample_demo_data(api_key=cleaned_key)
                        st.success(
                            f"Loaded {demo_stats['total_chunks']} demo chunks "
                            f"({demo_stats['amm_fim_chunks']} AMM/FIM, {demo_stats['mel_chunks']} MEL) "
                            f"via `{demo_stats['embedding_model']}`."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to load sample A320 data: {exc}")

        if indexed_docs:
            with st.expander("Indexed PDFs", expanded=False):
                for doc in indexed_docs:
                    st.markdown(
                        f"- **[{doc['doc_type']}]** `{doc['filename']}` "
                        f"({doc['page_count']}p / {doc['chunk_count']} chunks)"
                    )
            if st.button("Clear Vector Store", width="stretch"):
                engine.clear_documents()
                st.success("Cleared all indexed documents from ChromaDB.")
                st.rerun()
        else:
            st.info("No manuals indexed yet. Click **⚡ Load Sample A320 Data** or upload PDFs in Tab 1 / Tab 2.")

    return cleaned_key


def render_tab_troubleshooting(
    engine: AeroMindRAGEngine,
    api_key: str,
    aircraft_status: dict[str, Any],
) -> None:
    """Tab 1: Strictly grounded AMM / FIM AI Troubleshooting chat with presets & Job Card generator."""
    st.subheader("AI Troubleshooting (AMM / FIM Search)")
    st.caption(
        "Upload Airbus A320 AMM or FIM PDF manuals, then query ECAM warnings or fault symptoms. "
        "Responses are strictly grounded in uploaded documentation with page-level traceability."
    )

    with st.expander("Upload & Index AMM / FIM PDF Manuals", expanded=True):
        col_up, col_meta = st.columns([3, 1])
        with col_up:
            uploaded_files = st.file_uploader(
                "Upload one or more AMM / FIM PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                key="amm_fim_uploader",
            )
        with col_meta:
            doc_type = st.selectbox(
                "Manual Tag",
                options=["FIM", "AMM"],
                index=0,
                help="Tag uploaded manual(s) as AMM (Aircraft Maintenance Manual) or FIM (Fault Isolation Manual).",
                key="amm_fim_doc_type",
            )
            process_btn = st.button(
                "Process & Index PDFs",
                type="primary",
                width="stretch",
                disabled=not uploaded_files,
                key="process_amm_fim_btn",
            )

        if process_btn and uploaded_files:
            if not api_key:
                st.error("Please enter your Gemini API Key in the sidebar before indexing PDFs.")
            else:
                progress = st.progress(0.0, text="Extracting and embedding PDF chunks...")
                status_box = st.empty()
                successes = []
                total_files = len(uploaded_files)
                for idx, uploaded_file in enumerate(uploaded_files):
                    try:
                        def _on_progress(
                            done_chunks: int,
                            total_chunks: int,
                            model_name: str,
                            file_idx: int = idx,
                            fname: str = uploaded_file.name,
                        ) -> None:
                            status_box.empty()
                            frac = (file_idx + (done_chunks / max(total_chunks, 1))) / total_files
                            progress.progress(
                                min(frac, 1.0),
                                text=f"Indexing `{fname}` ({done_chunks}/{total_chunks} chunks via `{model_name}`)...",
                            )

                        stats = engine.ingest_pdf(
                            pdf_bytes=uploaded_file.getvalue(),
                            filename=uploaded_file.name,
                            doc_type=doc_type,
                            api_key=api_key,
                            progress_callback=_on_progress,
                            status_callback=lambda msg: status_box.warning(msg),
                        )
                        successes.append(stats)
                    except Exception as exc:
                        st.error(f"Failed to process `{uploaded_file.name}`: {exc}")
                    progress.progress((idx + 1) / total_files)
                status_box.empty()
                progress.empty()
                if successes:
                    summary_lines = [
                        f"`{s['filename']}` ({s['doc_type']}): {s['pages_processed']} pages, "
                        f"{s['chunks_stored']} chunks (`{s['embedding_model']}`)"
                        for s in successes
                    ]
                    st.success("Indexed successfully:\n- " + "\n- ".join(summary_lines))
                    st.rerun()

        indexed_amm_fim = engine.list_indexed_documents(doc_types=["AMM", "FIM"])
        if indexed_amm_fim:
            st.markdown("**Indexed Troubleshooting Manuals:**")
            st.dataframe(
                pd.DataFrame(indexed_amm_fim).rename(
                    columns={
                        "doc_type": "Type",
                        "filename": "Document Name",
                        "page_count": "Pages",
                        "chunk_count": "Chunks",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No AMM or FIM PDFs indexed yet.")

    st.divider()

    filter_col, clear_col = st.columns([3, 1])
    with filter_col:
        search_scope = st.radio(
            "Search Scope",
            options=["AMM & FIM", "FIM Only", "AMM Only"],
            horizontal=True,
            key="troubleshooting_scope",
        )
    with clear_col:
        st.write("")
        if st.button("Clear Chat History", width="stretch"):
            st.session_state["troubleshooting_messages"] = []
            st.rerun()

    if "troubleshooting_messages" not in st.session_state:
        st.session_state["troubleshooting_messages"] = []

    assistant_idx = 0
    for msg_idx, msg in enumerate(st.session_state["troubleshooting_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                assistant_idx += 1
                sources = msg.get("sources", [])
                render_source_excerpts(sources, label="View Source Excerpts")
                with st.expander("📄 Generate Maintenance Job Card", expanded=False):
                    job_card_text = build_maintenance_job_card(
                        query=msg.get("query", "Reported ECAM / Maintenance Fault"),
                        answer=msg["content"],
                        sources=sources,
                        aircraft_status=aircraft_status,
                        timestamp_utc=msg.get("timestamp_utc", _utc_now().strftime("%Y-%m-%d %H:%M UTC")),
                        card_seq=assistant_idx,
                    )
                    st.code(job_card_text, language=None)
                    st.download_button(
                        "⬇️ Download Printable Work Order (.txt)",
                        data=job_card_text,
                        file_name=f"JobCard_{aircraft_status['registration']}_{assistant_idx:03d}.txt",
                        mime="text/plain",
                        key=f"dl_job_card_{msg_idx}",
                    )

    st.markdown("**Quick-Fill ECAM / Fault Presets:**")
    ecam_presets = [
        "ENG 1 OIL TANK LOCATION",
        "BRAKES ANTI SKID/NWS FAULT",
        "TRAS / THRUST REVERSER FAULT",
    ]
    ecam_cols = st.columns(3)
    preset_clicked_query: str | None = None
    for col, fault_text in zip(ecam_cols, ecam_presets):
        if col.button(fault_text, width="stretch", key=f"ecam_preset_{fault_text}"):
            preset_clicked_query = fault_text

    typed_query = st.chat_input(
        "Enter ECAM warning or fault symptom (e.g., 'BRAKES ANTI SKID/NWS FAULT')..."
    )
    active_query = preset_clicked_query or typed_query

    if active_query:
        st.session_state["troubleshooting_messages"].append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        scope_map = {
            "AMM & FIM": ["AMM", "FIM"],
            "FIM Only": ["FIM"],
            "AMM Only": ["AMM"],
        }
        now_str = _utc_now().strftime("%Y-%m-%d %H:%M UTC")

        with st.chat_message("assistant"):
            if not api_key:
                err_msg = "Gemini API Key is missing. Please set `GEMINI_API_KEY` in `.env` or enter it in the sidebar."
                st.error(err_msg)
                st.session_state["troubleshooting_messages"].append(
                    {
                        "role": "assistant",
                        "content": err_msg,
                        "sources": [],
                        "query": active_query,
                        "timestamp_utc": now_str,
                    }
                )
            else:
                with st.spinner("Searching AMM/FIM vector store and verifying grounded citations..."):
                    try:
                        result = engine.answer_troubleshooting_query(
                            query=active_query,
                            api_key=api_key,
                            doc_types=scope_map[search_scope],
                        )
                        answer_text = result["answer"]
                        sources = result["sources"]
                        st.markdown(answer_text)
                        render_source_excerpts(sources, label="View Source Excerpts")

                        card_num = assistant_idx + 1
                        with st.expander("📄 Generate Maintenance Job Card", expanded=False):
                            job_card_text = build_maintenance_job_card(
                                query=active_query,
                                answer=answer_text,
                                sources=sources,
                                aircraft_status=aircraft_status,
                                timestamp_utc=now_str,
                                card_seq=card_num,
                            )
                            st.code(job_card_text, language=None)
                            st.download_button(
                                "⬇️ Download Printable Work Order (.txt)",
                                data=job_card_text,
                                file_name=f"JobCard_{aircraft_status['registration']}_{card_num:03d}.txt",
                                mime="text/plain",
                                key=f"dl_job_card_live_{len(st.session_state['troubleshooting_messages'])}",
                            )

                        st.session_state["troubleshooting_messages"].append(
                            {
                                "role": "assistant",
                                "content": answer_text,
                                "sources": sources,
                                "query": active_query,
                                "timestamp_utc": now_str,
                            }
                        )
                    except Exception as exc:
                        err_msg = f"Troubleshooting query failed: {exc}"
                        st.error(err_msg)
                        st.session_state["troubleshooting_messages"].append(
                            {
                                "role": "assistant",
                                "content": err_msg,
                                "sources": [],
                                "query": active_query,
                                "timestamp_utc": now_str,
                            }
                        )


def render_mel_result_card(
    component: str,
    flight_condition: str,
    decision: dict[str, Any],
    sources: list[dict[str, Any]],
    aircraft_status: dict[str, Any],
    evaluated_at_utc: datetime,
) -> None:
    """Render the structured MEL Go / Go-If / No-Go output card, UTC expiry, and Tech Log entry."""
    status = decision.get("status", "INSUFFICIENT_DATA")
    mel_item = decision.get("mel_item_number", "Not found")
    repair_cat = decision.get("repair_category", "N/A")
    interval_details = decision.get("repair_interval_details", "")
    summary = decision.get("dispatch_summary", "")
    condition_impact = decision.get("condition_impact", "")
    m_procs = decision.get("maintenance_procedures", []) or []
    o_procs = decision.get("operational_procedures", []) or []
    citations = decision.get("citations", []) or []

    expiry_display, expiry_note = calculate_mel_expiry_utc(
        repair_category=repair_cat,
        status=status,
        discovery_utc=evaluated_at_utc,
    )

    status_styles = {
        "GO": ("mel-go", "✅ GO — DISPATCH PERMITTED"),
        "GO-IF": ("mel-go-if", "⚠️ GO-IF (CONDITIONAL) — DISPATCH SUBJECT TO PROCEDURES"),
        "NO-GO": ("mel-no-go", "🛑 NO-GO — AIRCRAFT GROUNDED / DISPATCH PROHIBITED"),
        "INSUFFICIENT_DATA": ("mel-unknown", "❓ INSUFFICIENT MEL DATA — MANUAL VERIFICATION REQUIRED"),
    }
    css_class, banner_title = status_styles.get(status, status_styles["INSUFFICIENT_DATA"])

    safe_summary = html.escape(summary)
    safe_condition = html.escape(condition_impact)

    st.markdown(
        f"""
        <div class="mel-status-card {css_class}">
            <div class="mel-status-badge">{banner_title}</div>
            <div><strong>Engineering Rationale:</strong> {safe_summary}</div>
            <div style="margin-top:0.35rem;"><strong>Condition Impact:</strong> {safe_condition}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns([1, 1, 1.4, 1.6])
    m1.metric("MEL Item Ref", mel_item)
    m2.metric("Repair Category", f"Cat {repair_cat}" if repair_cat in ("A", "B", "C", "D") else "N/A")
    m3.metric("Repair Expiration (UTC)", expiry_display)
    with m4:
        st.markdown("**Interval Limit & Rule**")
        st.write(interval_details or REPAIR_CATEGORY_LIMITS.get(repair_cat, "Not specified"))
        st.caption(expiry_note)

    st.write("")
    col_m, col_o = st.columns(2)
    with col_m:
        st.markdown("#### 🔧 (M) Maintenance Procedures")
        if m_procs:
            items_html = "".join(f"<li>{html.escape(step)}</li>" for step in m_procs)
            st.markdown(f'<div class="mel-proc-box"><ol>{items_html}</ol></div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="mel-proc-box"><em>No specific (M) Maintenance Procedures listed in the retrieved MEL excerpts.</em></div>',
                unsafe_allow_html=True,
            )

    with col_o:
        st.markdown("#### 🧑‍✈️ (O) Operational Procedures")
        if o_procs:
            items_html = "".join(f"<li>{html.escape(step)}</li>" for step in o_procs)
            st.markdown(f'<div class="mel-proc-box"><ol>{items_html}</ol></div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="mel-proc-box"><em>No specific (O) Operational Procedures listed in the retrieved MEL excerpts.</em></div>',
                unsafe_allow_html=True,
            )

    if citations:
        citation_lines = "<br>".join(f"• {html.escape(c)}" for c in citations)
    else:
        citation_lines = "No MEL item/page citations available."

    st.markdown(
        f'<div class="citation-box"><strong>Exact MEL Item & Page Citations:</strong><br>{citation_lines}</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("#### 📝 Aircraft Tech Log Deferral Entry (Copyable)")
    tech_log_text = build_tech_log_deferral_entry(
        component=component,
        flight_condition=flight_condition,
        decision=decision,
        aircraft_status=aircraft_status,
        discovery_utc=evaluated_at_utc,
    )
    st.code(tech_log_text, language=None)

    render_source_excerpts(sources, label="View Retrieved MEL Source Excerpts")


def render_tab_mel_checker(
    engine: AeroMindRAGEngine,
    api_key: str,
    aircraft_status: dict[str, Any],
) -> None:
    """Tab 2: Structured MEL Go / No-Go Dispatch Checker."""
    st.subheader("MEL Go / No-Go Checker (ATA 32)")
    st.caption(
        "Upload an Airbus A320 MEL/MMEL PDF (filtered strictly by doc_type == 'MEL') to check dispatch eligibility, "
        "repair interval category, UTC expiration date, and (M) / (O) procedures."
    )

    with st.expander("Upload & Select MEL PDF Document", expanded=True):
        up_col, btn_col = st.columns([3, 1])
        with up_col:
            mel_files = st.file_uploader(
                "Upload MEL PDF manual(s)",
                type=["pdf"],
                accept_multiple_files=True,
                key="mel_uploader",
            )
        with btn_col:
            st.write("")
            mel_index_btn = st.button(
                "Index MEL PDF(s)",
                type="primary",
                width="stretch",
                disabled=not mel_files,
                key="process_mel_btn",
            )

        if mel_index_btn and mel_files:
            if not api_key:
                st.error("Please enter your Gemini API Key in the sidebar before indexing MEL PDFs.")
            else:
                progress = st.progress(0.0, text="Indexing MEL PDF(s)...")
                status_box = st.empty()
                indexed_ok = []
                total_mel = len(mel_files)
                for idx, mel_file in enumerate(mel_files):
                    try:
                        def _on_mel_progress(
                            done_chunks: int,
                            total_chunks: int,
                            model_name: str,
                            file_idx: int = idx,
                            fname: str = mel_file.name,
                        ) -> None:
                            status_box.empty()
                            frac = (file_idx + (done_chunks / max(total_chunks, 1))) / total_mel
                            progress.progress(
                                min(frac, 1.0),
                                text=f"Indexing MEL `{fname}` ({done_chunks}/{total_chunks} chunks via `{model_name}`)...",
                            )

                        stats = engine.ingest_pdf(
                            pdf_bytes=mel_file.getvalue(),
                            filename=mel_file.name,
                            doc_type="MEL",
                            api_key=api_key,
                            progress_callback=_on_mel_progress,
                            status_callback=lambda msg: status_box.warning(msg),
                        )
                        indexed_ok.append(stats)
                    except Exception as exc:
                        st.error(f"Failed to index `{mel_file.name}`: {exc}")
                    progress.progress((idx + 1) / total_mel)
                status_box.empty()
                progress.empty()
                if indexed_ok:
                    st.success(
                        "Indexed MEL document(s): "
                        + ", ".join(
                            f"`{s['filename']}` ({s['chunks_stored']} chunks via `{s['embedding_model']}`)"
                            for s in indexed_ok
                        )
                    )
                    st.rerun()

        mel_docs = engine.list_indexed_documents(doc_types=["MEL"])
        mel_options = ["All Uploaded MELs"] + [d["filename"] for d in mel_docs]
        selected_mel = st.selectbox(
            "Active MEL Source Document",
            options=mel_options,
            index=0,
            help="Filter vector retrieval to a specific uploaded MEL PDF or search across all indexed MEL files.",
            key="selected_mel_doc",
        )
        if not mel_docs:
            st.warning("No MEL PDF is currently indexed. Upload an ATA 32 MEL PDF above to evaluate dispatch.")

    st.divider()

    if "mel_component_input" not in st.session_state:
        st.session_state["mel_component_input"] = "Green Braking"

    st.markdown("**Quick-Fill ATA 32 Component Presets:**")
    preset_cols = st.columns(4)
    presets = [
        "Green Braking",
        "Yellow Braking",
        "BSCU Channel",
        "Brake Temp",
    ]
    for col, preset_name in zip(preset_cols, presets):
        if col.button(preset_name, width="stretch", key=f"preset_{preset_name}"):
            st.session_state["mel_component_input"] = preset_name

    with st.form("mel_evaluation_form"):
        c1, c2 = st.columns([3, 2])
        with c1:
            inop_component = st.text_input(
                "Inoperative Component",
                key="mel_component_input",
                placeholder="e.g., Green Braking, Yellow Braking, BSCU Channel, Brake Temp, Normal Braking",
            )
        with c2:
            flight_condition = st.selectbox(
                "Runway / Flight Condition",
                options=[
                    "Dry Runway",
                    "Wet / Contaminated Runway",
                    "Night / Low Visibility",
                ],
                index=0,
            )

        additional_context = st.text_input(
            "Optional Dispatch Remarks / Quantity Inoperative",
            placeholder="e.g., 1 of 4 brake temp sensors inoperative; BSCU Channel 1 fault",
        )
        submitted = st.form_submit_button("Evaluate MEL Go / No-Go", type="primary", width="stretch")

    if submitted:
        if not inop_component.strip():
            st.error("Please enter an inoperative ATA 32 component.")
        elif not api_key:
            st.error("Please enter your Gemini API Key in the sidebar to run MEL analysis.")
        else:
            with st.spinner("Evaluating MEL dispatch relief, repair category, and (M)/(O) procedures..."):
                try:
                    mel_result = engine.evaluate_mel_dispatch(
                        component=inop_component.strip(),
                        flight_condition=flight_condition,
                        api_key=api_key,
                        additional_context=additional_context.strip(),
                        selected_mel_filename=selected_mel,
                    )
                    st.session_state["last_mel_result"] = {
                        "component": inop_component.strip(),
                        "condition": flight_condition,
                        "result": mel_result,
                        "evaluated_at_utc": _utc_now(),
                    }
                except Exception as exc:
                    st.error(f"MEL evaluation failed: {exc}")

    if "last_mel_result" in st.session_state:
        saved = st.session_state["last_mel_result"]
        st.markdown(f"### Dispatch Evaluation: `{saved['component']}` — *{saved['condition']}*")
        render_mel_result_card(
            component=saved["component"],
            flight_condition=saved["condition"],
            decision=saved["result"]["decision"],
            sources=saved["result"]["sources"],
            aircraft_status=aircraft_status,
            evaluated_at_utc=saved.get("evaluated_at_utc", _utc_now()),
        )


def build_rul_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Create a color-coded Plotly horizontal bar chart of Remaining Useful Life (RUL %)."""
    chart_df = df.sort_values(by="rul_pct", ascending=False).copy()
    chart_df["label"] = chart_df["part_number"] + " — " + chart_df["component_name"]

    color_map = {
        "Critical": "#dc2626",
        "Warning": "#f59e0b",
        "Normal": "#16a34a",
    }
    colors = [color_map.get(status, "#64748b") for status in chart_df["status"]]

    hover_text = [
        (
            f"<b>{row['component_name']}</b> ({row['part_number']})<br>"
            f"Status: <b>{row['status']}</b><br>"
            f"RUL: <b>{row['rul_pct']:.1f}%</b> (Limited by {row['limiting_factor']})<br>"
            f"Flight Cycles: {int(row['current_fc']):,} / {int(row['limit_fc']):,} ({row['fc_usage_pct']:.1f}%)<br>"
            f"Flight Hours: {row['current_fh']:,.1f} / {row['limit_fh']:,.1f} ({row['fh_usage_pct']:.1f}%)"
        )
        for _, row in chart_df.iterrows()
    ]

    fig = go.Figure(
        go.Bar(
            x=chart_df["rul_pct"],
            y=chart_df["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:.1f}% RUL ({status})" for val, status in zip(chart_df["rul_pct"], chart_df["status"])],
            textposition="outside",
            hovertext=hover_text,
            hoverinfo="text",
        )
    )

    fig.add_vline(
        x=10,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text="Critical (10% RUL)",
        annotation_position="top",
        annotation=dict(
            xanchor="right",
            xshift=-6,
            yshift=8,
            font=dict(color="#dc2626", size=11),
        ),
    )
    fig.add_vline(
        x=25,
        line_dash="dot",
        line_color="#f59e0b",
        annotation_text="Warning (25% RUL)",
        annotation_position="top",
        annotation=dict(
            xanchor="left",
            xshift=6,
            yshift=8,
            font=dict(color="#d97706", size=11),
        ),
    )

    fig.update_layout(
        title=dict(
            text="Remaining Useful Life (RUL %) by ATA 32 Component",
            y=0.97,
        ),
        xaxis_title="Remaining Useful Life (%)",
        yaxis_title="",
        xaxis=dict(range=[0, 118]),
        yaxis=dict(automargin=True),
        height=410,
        margin=dict(l=20, r=40, t=82, b=40),
        showlegend=False,
    )
    return fig


def render_tab_llp_tracker() -> None:
    """Tab 3: ATA 32 Flight Cycle & Life Limited Parts (LLP) Tracker backed by SQLite."""
    st.subheader("ATA 32 Flight Cycle & LLP Tracker")
    st.caption(
        "SQLite-backed (`aeromind_mvp.db`) Life Limited Parts monitor for Airbus A320-214 (HS-TXA) Landing Gear."
    )

    components = database.get_all_components()
    df = pd.DataFrame(components)

    total_parts = len(df)
    critical_count = int((df["status"] == "Critical").sum())
    warning_count = int((df["status"] == "Warning").sum())

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Tracked Parts", total_parts)
    k2.metric(
        "Critical Alerts (>90% usage)",
        critical_count,
        delta=f"{critical_count} immediate action" if critical_count > 0 else "0 critical",
        delta_color="inverse" if critical_count > 0 else "normal",
    )
    k3.metric(
        "Warning Alerts (75–90% usage)",
        warning_count,
        delta=f"{warning_count} plan replacement" if warning_count > 0 else "0 warning",
        delta_color="off",
    )

    if critical_count > 0:
        critical_names = ", ".join(
            f"{row['part_number']} ({row['component_name']} — {row['max_usage_pct']:.1f}% used)"
            for _, row in df[df["status"] == "Critical"].iterrows()
        )
        st.error(f"**Critical LLP Threshold Exceeded (>90%):** {critical_names}")

    st.plotly_chart(build_rul_bar_chart(df), width="stretch")

    st.markdown("#### Component Life Limits & Current Utilization")
    display_df = pd.DataFrame(
        {
            "P/N": df["part_number"],
            "Component": df["component_name"],
            "ATA": df["ata_chapter"],
            "FC (Cur / Lim)": [f"{int(c):,} / {int(l):,}" for c, l in zip(df["current_fc"], df["limit_fc"])],
            "FC %": df["fc_usage_pct"],
            "FH (Cur / Lim)": [f"{c:,.1f} / {l:,.0f}" for c, l in zip(df["current_fh"], df["limit_fh"])],
            "FH %": df["fh_usage_pct"],
            "RUL %": df["rul_pct"],
            "Driver": df["limiting_factor"],
            "Status": df["status"],
        }
    )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "P/N": st.column_config.TextColumn(width="small"),
            "Component": st.column_config.TextColumn(width="medium"),
            "ATA": st.column_config.TextColumn(width="small"),
            "FC (Cur / Lim)": st.column_config.TextColumn(width="small"),
            "FC %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%", width="small"),
            "FH (Cur / Lim)": st.column_config.TextColumn(width="small"),
            "FH %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%", width="small"),
            "RUL %": st.column_config.NumberColumn(format="%.1f%%", width="small"),
            "Driver": st.column_config.TextColumn(width="small"),
            "Status": st.column_config.TextColumn(width="small"),
        },
    )

    st.divider()
    st.markdown("#### 🛫 Simulate New Flight")
    with st.form("log_flight_form"):
        f1, f2, f3 = st.columns([1, 1, 2])
        with f1:
            added_fh = st.number_input(
                "+Flight Hours (FH)",
                min_value=0.0,
                max_value=500.0,
                value=2.5,
                step=0.5,
                format="%.1f",
            )
        with f2:
            added_fc = st.number_input(
                "+Flight Cycles (FC)",
                min_value=0,
                max_value=200,
                value=1,
                step=1,
            )
        with f3:
            flight_notes = st.text_input(
                "Flight / Sector Notes (Optional)",
                placeholder="e.g., A320 BKK-SIN revenue sector",
            )

        submit_flight = st.form_submit_button("Log Flight", type="primary", width="stretch")

    if submit_flight:
        try:
            database.log_flight(added_fh=float(added_fh), added_fc=int(added_fc), notes=flight_notes)
            st.toast(f"Logged +{added_fh:.1f} FH and +{int(added_fc)} FC to SQLite.", icon="✈️")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    col_logs, col_reset = st.columns([3, 1])
    with col_logs:
        logs = database.get_flight_logs(limit=10)
        with st.expander(f"Recent Flight Log History ({len(logs)})", expanded=False):
            if logs:
                st.dataframe(
                    pd.DataFrame(logs).rename(
                        columns={
                            "id": "Log #",
                            "logged_at": "Timestamp",
                            "added_fh": "+FH",
                            "added_fc": "+FC",
                            "notes": "Notes",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No simulated flights logged yet.")
    with col_reset:
        st.write("")
        if st.button("Reset Demo Data", width="stretch", help="Restore initial HS-TXA hours & 5 ATA 32 LLPs"):
            database.reset_demo_data()
            st.toast("Reset SQLite database to initial seeded values.", icon="🔄")
            st.rerun()


def main() -> None:
    database.init_db()
    aircraft_status = database.get_aircraft_status()
    engine = get_rag_engine()

    render_safety_banner()
    api_key = render_sidebar(engine, aircraft_status)

    st.title("AeroMind MRO — Initial Prototype")
    render_aircraft_status_banner(aircraft_status)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 AI Troubleshooting",
            "📋 MEL Go / No-Go",
            "📊 LLP & Cycle Tracker",
        ]
    )

    with tab1:
        render_tab_troubleshooting(engine, api_key, aircraft_status)

    with tab2:
        render_tab_mel_checker(engine, api_key, aircraft_status)

    with tab3:
        render_tab_llp_tracker()


if __name__ == "__main__":
    main()
