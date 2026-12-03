"""RAG & MEL evaluation engine using PyMuPDF, ChromaDB, and Google GenAI SDK."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import chromadb
from chromadb.config import Settings
import pymupdf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "aeromind_ata32_manuals"
GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 50
EMBEDDING_BATCH_DELAY_SECONDS = 2.0
RATE_LIMIT_MAX_RETRIES = 3
RATE_LIMIT_BACKOFF_SECONDS = 40.0
MEL_TOP_K = 15

VALID_DOC_TYPES = ("AMM", "FIM", "MEL")

# Airbus A320 ATA 32 & ATA 70 domain terminology expansions for improved MMEL/AMM/FIM semantic retrieval.
A320_TERMINOLOGY_EXPANSIONS: dict[str, str] = {
    "normal braking": "Green Braking System Normal Braking Hydraulic",
    "green braking": "Green Braking System Normal Braking Hydraulic",
    "alternate braking": "Yellow Braking System Alternate Braking Accumulator",
    "yellow braking": "Yellow Braking System Alternate Braking Accumulator",
    "anti-skid": "BSCU Channel Tachometer Anti-Skid System",
    "antiskid": "BSCU Channel Tachometer Anti-Skid System",
    "bscu": "Brake and Steering Control Unit BSCU Channel Anti-Skid Tachometer",
    "brake temperature": "Brake Temperature Monitoring System BTMU Brake Temp Sensor",
    "brake temp": "Brake Temperature Monitoring System BTMU Brake Temp Sensor",
    "nose wheel steering": "NWS BSCU Steering Control",
    "nws": "Nose Wheel Steering NWS BSCU",
    "tras": "Thrust Reverser Actuation System HCU Translating Cowl",
}

# Built-in realistic Airbus A320 demo excerpts for zero-PDF cold-start demos on Streamlit Cloud.
SAMPLE_A320_DEMO_EXCERPTS: list[dict[str, Any]] = [
    {
        "filename": "A320_Sample_AMM_ATA70_Engine.pdf",
        "doc_type": "AMM",
        "page_number": 12,
        "text": (
            "AIRBUS A320 AMM — ATA 79-11-00 — ENGINE OIL STORAGE (PW1100G / CFM56)\n"
            "TASK 79-11-00-200-001: ENG 1 OIL TANK LOCATION AND SERVICING ACCESS\n"
            "1. Location: The Engine 1 oil tank is mounted on the right-hand (RH) side of the fan case "
            "at approximately the 3 o'clock to 4 o'clock position (aft looking forward), directly behind "
            "the right-hand fan cowl door.\n"
            "2. Access: Open RH oil servicing access door 412AR on the right fan cowl (or open RH fan cowl "
            "door 412AR/416BR for full tank inspection).\n"
            "3. Capacity & Sight Glass: Usable tank capacity is 20.0 US quarts (19.0 liters). Check oil level "
            "via the sight glass gauge between 5 and 30 minutes after engine shutdown. Maintain level between "
            "MIN (14 qt) and MAX (20 qt) marks.\n"
            "4. Servicing & Safety: Use approved MIL-PRF-23699 HTS turbine oil via the gravity fill cap or "
            "pressure fill port. Ensure gravity fill cap latch is locked flush and access panel 412AR is "
            "securely latched before engine start."
        ),
    },
    {
        "filename": "A320_Sample_FIM_ATA32_Brakes.pdf",
        "doc_type": "FIM",
        "page_number": 24,
        "text": (
            "AIRBUS A320 FIM — ATA 32-42-00 — ANTI-SKID AND NOSE WHEEL STEERING\n"
            "TASK 32-42-00-810-801: ECAM WARNING 'BRAKES ANTI SKID/NWS FAULT'\n"
            "1. Possible Causes: BSCU (Brake and Steering Control Unit) Channel 1 or Channel 2 fault, "
            "wheel speed tachometer transducer open/short circuit, A/SKID & N/W STRG selector switch fault, "
            "or loss of Green hydraulic braking servo-valve feedback.\n"
            "2. Fault Isolation Steps:\n"
            "   a) On MCDU, open CFDS -> LAST LEG REPORT / POST FLIGHT REPORT and record Class 1 WHEEL/BSCU "
            "fault codes.\n"
            "   b) Set A/SKID & N/W STRG toggle switch (panel 402VU) to OFF for 5 seconds, then back to ON "
            "to perform a ground BSCU reset (aircraft stationary, parking brake ON).\n"
            "   c) Run BSCU Ground Scanning / BITE test via MCDU (SYSTEM REPORT/TEST -> L/G -> BSCU).\n"
            "   d) If tachometer fault persists, disconnect affected wheel tachometer transducer connector and "
            "verify coil resistance is within 275 to 365 Ohms per AMM 32-42-18-710-001.\n"
            "   e) If BSCU channel fault remains hard-latched, replace BSCU (FIN 10GG) per AMM 32-42-34-000-001 "
            "and complete Operational Test AMM 32-42-00-710-001."
        ),
    },
    {
        "filename": "A320_Sample_FIM_ATA78_Reverser.pdf",
        "doc_type": "FIM",
        "page_number": 18,
        "text": (
            "AIRBUS A320 FIM — ATA 78-31-00 — THRUST REVERSER ACTUATION SYSTEM (TRAS)\n"
            "TASK 78-31-00-810-804: ECAM 'ENG 1(2) REV FAULT' / TRAS FAULT ISOLATION\n"
            "1. System Overview: The Thrust Reverser Actuation System (TRAS) uses Hydraulic Control Unit (HCU) "
            "isolation and directional control valves commanded by FADEC/EEC via EIU discrete signals.\n"
            "2. Fault Isolation Steps:\n"
            "   a) Pull CFDS -> SYSTEM REPORT/TEST -> ENG -> FADEC -> CLASS 1 FAULTS to identify specific "
            "TRAS fault (HCU Isolation Valve, Lock Actuator, LVDT position sensor, or Translating Cowl Switch).\n"
            "   b) Verify thrust reverser stow/lock microswitches and translating cowl mechanical alignment "
            "visually (ensure zero gap at cowl trailing edge).\n"
            "   c) Check HCU electrical harness connectors for moisture ingress or bent pins.\n"
            "   d) Before any hands-on actuator work, deactivate and mechanically lock out the thrust reverser "
            "per AMM 78-31-00-040-001 (install lockout pins and placard cockpit).\n"
            "   e) After rectification, perform Thrust Reverser Operational Test per AMM 78-31-00-710-001."
        ),
    },
    {
        "filename": "A320_Sample_MMEL_ATA32.pdf",
        "doc_type": "MEL",
        "page_number": 3,
        "text": (
            "AIRBUS A320 MMEL — ATA 32 LANDING GEAR — BRAKING SYSTEMS\n"
            "MEL ITEM 32-42-01A: Green Braking System (Normal Braking System)\n"
            "Repair Interval Category: B (3 consecutive calendar days, excluding day of discovery).\n"
            "Number Installed: 1 | Number Required for Dispatch: 0 (Conditional).\n"
            "Remarks / Exceptions:\n"
            "- May be inoperative ONLY for DRY RUNWAY operations (GO-IF on Dry Runway).\n"
            "- DISPATCH PROHIBITED (NO-GO) on Wet or Contaminated Runways, or during Night / Low Visibility "
            "CAT II/III autoland approaches.\n"
            "- (M) Maintenance Procedures: Deactivate Green Normal Braking servo-valve circuit, verify Yellow "
            "Alternate Braking System and Parking Brake Accumulator pressure in green band (3,000 PSI) per "
            "AMM 32-42-00-040-001, and install inoperative placard on center pedestal.\n"
            "- (O) Operational Procedures: Dispatch on Dry Runway only. Apply Alternate Braking landing distance "
            "factor (1.75x unfactored dry runway landing distance). Limit alternate brake pedal application to "
            "1,000 PSI maximum to prevent wheel lockup."
        ),
    },
    {
        "filename": "A320_Sample_MMEL_ATA32.pdf",
        "doc_type": "MEL",
        "page_number": 4,
        "text": (
            "AIRBUS A320 MMEL — ATA 32 LANDING GEAR — BRAKING SYSTEMS\n"
            "MEL ITEM 32-43-01A: Yellow Braking System (Alternate Braking System)\n"
            "Repair Interval Category: C (10 consecutive calendar days, excluding day of discovery).\n"
            "Number Installed: 1 | Number Required for Dispatch: 0 (Conditional).\n"
            "Remarks / Exceptions:\n"
            "- May be inoperative provided the Green Normal Braking System and Anti-Skid System are fully "
            "operative (GO-IF on Dry Runway and Wet/Contaminated Runway if crosswind <= 15 kt; NO-GO if "
            "Green Braking System is also degraded).\n"
            "- (M) Maintenance Procedures: Inspect Yellow hydraulic brake manifold and accumulator for external "
            "leaks, verify Green Normal Braking operational test satisfactory per AMM 32-42-00-710-001, and "
            "verify Parking Brake accumulator holds pressure.\n"
            "- (O) Operational Procedures: Verify Green Normal Braking active prior to taxi. Brief crew that "
            "Alternate Braking is unavailable; restrict operations on wet/contaminated runways to max 15 kt crosswind."
        ),
    },
    {
        "filename": "A320_Sample_MMEL_ATA32.pdf",
        "doc_type": "MEL",
        "page_number": 5,
        "text": (
            "AIRBUS A320 MMEL — ATA 32 LANDING GEAR — BRAKE & STEERING CONTROL\n"
            "MEL ITEM 32-42-02A: BSCU Channel (Brake and Steering Control Unit — Anti-Skid / NWS)\n"
            "Repair Interval Category: C (10 consecutive calendar days, excluding day of discovery).\n"
            "Number Installed: 2 Channels | Number Required for Dispatch: 1 Channel.\n"
            "Remarks / Exceptions:\n"
            "- One (1) BSCU channel may be inoperative provided the remaining BSCU channel operates normally "
            "(GO-IF across Dry, Wet/Contaminated, and Night/Low Visibility conditions when 1 channel is healthy).\n"
            "- Both BSCU channels inoperative: DISPATCH PROHIBITED (NO-GO) due to total loss of Anti-Skid and "
            "Nose Wheel Steering.\n"
            "- (M) Maintenance Procedures: Perform CFDS BSCU BITE test (SYSTEM REPORT/TEST -> L/G -> BSCU) per "
            "AMM 32-42-00-740-001 to verify the remaining channel has zero active Class 1 faults.\n"
            "- (O) Operational Procedures: Confirm Anti-Skid and Nose Wheel Steering normal during initial taxi. "
            "Monitor ECAM WHEEL page during takeoff and landing roll; avoid autoland if single-channel redundancy "
            "conflicts with operator CAT III minimums."
        ),
    },
    {
        "filename": "A320_Sample_MMEL_ATA32.pdf",
        "doc_type": "MEL",
        "page_number": 6,
        "text": (
            "AIRBUS A320 MMEL — ATA 32 LANDING GEAR — BRAKE TEMPERATURE MONITORING\n"
            "MEL ITEM 32-47-01A: Brake Temperature Monitoring System (BTMU / Brake Temp Sensor)\n"
            "Repair Interval Category: C (10 consecutive calendar days, excluding day of discovery).\n"
            "Number Installed: 4 Wheel Sensors / 1 BTMU | Number Required for Dispatch: 0 (Conditional).\n"
            "Remarks / Exceptions:\n"
            "- One or more Brake Temperature indications (or BTMU) may be inoperative (GO-IF on Dry, Wet, "
            "and Night/Low Visibility operations) provided turnaround cooling intervals are strictly observed.\n"
            "- (M) Maintenance Procedures: Visually inspect affected main wheel brake assembly, wear indicator "
            "pins, and hydraulic lines for overheating or fluid leakage prior to each departure per AMM "
            "32-47-00-210-001.\n"
            "- (O) Operational Procedures: Observe a minimum 30-minute brake cooling period before takeoff "
            "following heavy braking or any rejected takeoff. Operate brake cooling fans (if installed) "
            "for at least 15 minutes after landing."
        ),
    },
]

REPAIR_CATEGORY_LIMITS: dict[str, str] = {
    "A": "Category A — Repair within the specific time interval stated in the MEL Remarks/Exceptions column.",
    "B": "Category B — Repair within 3 consecutive calendar days (72 hours), excluding the day of discovery.",
    "C": "Category C — Repair within 10 consecutive calendar days (240 hours), excluding the day of discovery.",
    "D": "Category D — Repair within 120 consecutive calendar days, excluding the day of discovery.",
    "N/A": "No dispatch repair interval applicable (NO-GO or item not found in uploaded MEL).",
}


class MELDecision(BaseModel):
    """Structured MEL Go / No-Go dispatch decision returned by Gemini."""

    status: Literal["GO", "GO-IF", "NO-GO", "INSUFFICIENT_DATA"] = Field(
        description=(
            "Dispatch status grounded ONLY in the retrieved MEL excerpts: "
            "'GO' if unconditional dispatch is permitted, "
            "'GO-IF' if dispatch is permitted subject to (M)/(O) procedures or operational restrictions, "
            "'NO-GO' if dispatch is prohibited under the given component/condition, "
            "'INSUFFICIENT_DATA' if the component is not covered by the retrieved MEL excerpts."
        )
    )
    mel_item_number: str = Field(
        description="Exact MEL item/sub-item reference (e.g. '32-42-01A'), or 'Not found'."
    )
    repair_category: Literal["A", "B", "C", "D", "N/A"] = Field(
        description="MEL Repair Interval Category ('A', 'B', 'C', 'D'), or 'N/A' if NO-GO or not found."
    )
    repair_interval_details: str = Field(
        description="Exact time limit stated in the MEL (e.g. '3 consecutive calendar days' or 'As specified in remarks')."
    )
    dispatch_summary: str = Field(
        description="Concise engineering justification grounded strictly in the retrieved MEL text."
    )
    condition_impact: str = Field(
        description="How the selected runway or flight condition impacts dispatch eligibility per the MEL excerpts."
    )
    maintenance_procedures: list[str] = Field(
        default_factory=list,
        description="List of (M) Maintenance Procedures required before dispatch. Empty list if none stated.",
    )
    operational_procedures: list[str] = Field(
        default_factory=list,
        description="List of (O) Operational Procedures / flight crew limitations required. Empty list if none stated.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Exact citations formatted as '<Document Filename> | MEL Item <number> | Page <page_number>'.",
    )


class AeroMindRAGEngine:
    """Handles PDF ingestion, local ChromaDB vector storage, and Gemini-powered RAG/MEL analysis."""

    def __init__(self, chroma_dir: Path = CHROMA_DIR) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.active_generation_model: str = GENERATION_MODEL
        self.active_embedding_model: str = EMBEDDING_MODEL
        self._resolved_gen_models: dict[str, str] = {}
        self._resolved_models: dict[str, str] = {}
        self._chroma_client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _get_genai_client(api_key: str) -> genai.Client:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise ValueError("Gemini API Key is required. Enter it in the sidebar configuration.")
        return genai.Client(api_key=cleaned_key)

    @staticmethod
    def extract_pdf_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
        """Extract cleaned text page-by-page from a PDF byte stream using PyMuPDF."""
        pages: list[dict[str, Any]] = []
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            for idx, page in enumerate(doc):
                raw_text = page.get_text("text") or ""
                # Normalize excessive spaces/blank lines while keeping structural line breaks.
                lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
                cleaned = "\n".join(lines)
                cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
                if cleaned:
                    pages.append({"page_number": idx + 1, "text": cleaned})
        return pages

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> list[str]:
        """Split page text into overlapping chunks preferring paragraph and line boundaries."""
        if not text:
            return []
        if len(text) <= chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                # Prefer splitting at a paragraph, newline, or sentence boundary within the second half.
                window_start = start + chunk_size // 2
                split_pos = -1
                for sep in ("\n\n", "\n", ". ", " "):
                    pos = text.rfind(sep, window_start, end)
                    if pos != -1:
                        split_pos = pos + len(sep)
                        break
                if split_pos != -1:
                    end = split_pos

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break
            start = max(end - chunk_overlap, start + 1)

        return chunks

    @staticmethod
    def _make_chunk_id(filename: str, doc_type: str, page_number: int, chunk_index: int) -> str:
        raw_key = f"{doc_type}::{filename}::p{page_number}::c{chunk_index}"
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _api_key_fingerprint(api_key: str) -> str:
        return hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _normalize_model_name(name: str) -> str:
        cleaned = (name or "").strip()
        if cleaned.startswith("models/"):
            return cleaned[len("models/") :]
        return cleaned

    @staticmethod
    def _is_not_found_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        if code == 404:
            return True
        msg = str(exc).upper()
        return "404" in msg or "NOT_FOUND" in msg or "IS NOT FOUND" in msg

    @staticmethod
    def _is_transient_rate_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        if code in (429, 500, 503):
            return True
        msg = str(exc).upper()
        return any(token in msg for token in ("429", "RESOURCE_EXHAUSTED", "RATE_LIMIT", "503", "UNAVAILABLE"))

    def _discover_embedding_model(
        self,
        client: genai.Client,
        exclude: set[str] | None = None,
    ) -> str:
        """Query client.models.list() and select an available model supporting embedContent."""
        excluded = {self._normalize_model_name(m) for m in (exclude or set())}
        candidates: list[str] = []

        for model in client.models.list():
            actions = (
                getattr(model, "supported_actions", None)
                or getattr(model, "supported_generation_methods", None)
                or []
            )
            supports_embed = any(str(action).lower() == "embedcontent" for action in actions)
            if not supports_embed:
                continue

            model_name = self._normalize_model_name(getattr(model, "name", ""))
            if model_name and model_name not in excluded:
                candidates.append(model_name)

        if not candidates:
            raise RuntimeError(
                "No available Gemini embedding model supporting 'embedContent' was found for this API key."
            )

        # Prefer gemini-embedding-001, then any other gemini-embedding model, then any embedding model.
        if EMBEDDING_MODEL in candidates:
            return EMBEDDING_MODEL
        for name in candidates:
            if "gemini-embedding" in name.lower():
                return name
        for name in candidates:
            if "embedding" in name.lower():
                return name
        return candidates[0]

    def _discover_generation_model(
        self,
        client: genai.Client,
        exclude: set[str] | None = None,
    ) -> str:
        """Query client.models.list() and select an available model supporting generateContent."""
        excluded = {self._normalize_model_name(m) for m in (exclude or set())}
        candidates: list[str] = []

        for model in client.models.list():
            actions = (
                getattr(model, "supported_actions", None)
                or getattr(model, "supported_generation_methods", None)
                or []
            )
            supports_generate = any(str(action).lower() == "generatecontent" for action in actions)
            if not supports_generate:
                continue

            model_name = self._normalize_model_name(getattr(model, "name", ""))
            if model_name and model_name not in excluded:
                candidates.append(model_name)

        if not candidates:
            raise RuntimeError(
                "No available Gemini LLM supporting 'generateContent' was found for this API key."
            )

        if GENERATION_MODEL in candidates:
            return GENERATION_MODEL

        # Avoid non-text/specialized variants when general Gemini text models are available.
        specialized_tokens = ("imagen", "veo", "tts", "audio", "image", "embedding", "live", "robotics")
        general_gemini = [
            name
            for name in candidates
            if "gemini" in name.lower() and not any(tok in name.lower() for tok in specialized_tokens)
        ]

        for pool in (general_gemini, candidates):
            for pattern in ("flash-lite", "flash", "pro"):
                for name in pool:
                    if pattern in name.lower():
                        return name
            if pool:
                return pool[0]

        return candidates[0]

    def _generate_content_with_fallback(
        self,
        client: genai.Client,
        api_key: str,
        contents: Any,
        config: types.GenerateContentConfig,
        max_retries: int = 2,
    ) -> Any:
        """Call generate_content with automatic 404 model fallback via client.models.list()."""
        key_fp = self._api_key_fingerprint(api_key)
        current_model = self._resolved_gen_models.get(key_fp, self.active_generation_model or GENERATION_MODEL)
        tried_models: set[str] = set()

        while True:
            for attempt in range(max_retries + 1):
                try:
                    response = client.models.generate_content(
                        model=current_model,
                        contents=contents,
                        config=config,
                    )
                    self._resolved_gen_models[key_fp] = current_model
                    self.active_generation_model = current_model
                    return response
                except Exception as exc:
                    if self._is_not_found_error(exc):
                        tried_models.add(self._normalize_model_name(current_model))
                        current_model = self._discover_generation_model(client, exclude=tried_models)
                        self._resolved_gen_models[key_fp] = current_model
                        self.active_generation_model = current_model
                        break  # Retry immediately with the newly discovered generateContent model.
                    if self._is_transient_rate_error(exc) and attempt < max_retries:
                        time.sleep(min(2.0 ** (attempt + 1), 10.0))
                        continue
                    raise

    def resolve_embedding_model(self, api_key: str, force_discover: bool = False) -> str:
        """Resolve and cache the active embedding model for the provided API key."""
        key_fp = self._api_key_fingerprint(api_key)
        if not force_discover and key_fp in self._resolved_models:
            self.active_embedding_model = self._resolved_models[key_fp]
            return self.active_embedding_model

        if force_discover:
            client = self._get_genai_client(api_key)
            discovered = self._discover_embedding_model(client)
            self._resolved_models[key_fp] = discovered
            self.active_embedding_model = discovered
            return discovered

        self.active_embedding_model = EMBEDDING_MODEL
        return EMBEDDING_MODEL

    def _embed_batch_with_fallback(
        self,
        client: genai.Client,
        api_key: str,
        batch: list[str],
        task_type: str,
        max_retries: int = RATE_LIMIT_MAX_RETRIES,
        backoff_seconds: float = RATE_LIMIT_BACKOFF_SECONDS,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[list[float]]:
        """Embed a batch of up to 50 chunks with 404 model fallback and 429 retry backoff."""
        key_fp = self._api_key_fingerprint(api_key)
        current_model = self._resolved_models.get(key_fp, self.active_embedding_model or EMBEDDING_MODEL)
        tried_models: set[str] = set()
        batch_contents = list(batch)

        while True:
            for attempt in range(max_retries + 1):
                try:
                    response = client.models.embed_content(
                        model=current_model,
                        contents=batch_contents,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                    if not response.embeddings:
                        raise RuntimeError("Embedding API returned no vectors.")
                    self._resolved_models[key_fp] = current_model
                    self.active_embedding_model = current_model
                    return [list(emb.values) for emb in response.embeddings]
                except Exception as exc:
                    if self._is_not_found_error(exc):
                        tried_models.add(self._normalize_model_name(current_model))
                        current_model = self._discover_embedding_model(client, exclude=tried_models)
                        self._resolved_models[key_fp] = current_model
                        self.active_embedding_model = current_model
                        break  # Immediately retry this batch with the discovered fallback model.
                    if self._is_transient_rate_error(exc) and attempt < max_retries:
                        retry_num = attempt + 1
                        if status_callback is not None:
                            status_callback(
                                f"Rate limit (429 RESOURCE_EXHAUSTED) hit — waiting {int(backoff_seconds)}s "
                                f"before retry {retry_num}/{max_retries}..."
                            )
                        time.sleep(backoff_seconds)
                        continue
                    raise

    def _embed_texts(
        self,
        api_key: str,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = EMBEDDING_BATCH_SIZE,
        batch_delay_seconds: float = EMBEDDING_BATCH_DELAY_SECONDS,
        progress_callback: Callable[[int, int, str], None] | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[list[float]]:
        """Generate dense embeddings in batches of up to 50 chunks with 2s pacing and 429 retry backoff."""
        client = self._get_genai_client(api_key)
        all_embeddings: list[list[float]] = []
        total_chunks = len(texts)
        effective_batch_size = max(1, min(int(batch_size), 50))
        total_batches = (total_chunks + effective_batch_size - 1) // effective_batch_size

        for batch_idx, start in enumerate(range(0, total_chunks, effective_batch_size), start=1):
            batch = texts[start : start + effective_batch_size]
            batch_vectors = self._embed_batch_with_fallback(
                client=client,
                api_key=api_key,
                batch=batch,
                task_type=task_type,
                status_callback=status_callback,
            )
            all_embeddings.extend(batch_vectors)

            if progress_callback is not None:
                progress_callback(min(start + len(batch), total_chunks), total_chunks, self.active_embedding_model)

            # Sleep 2 seconds between batches to stay within Gemini Free Tier RPM/TPM limits.
            if total_batches > 1 and batch_idx < total_batches and batch_delay_seconds > 0:
                time.sleep(batch_delay_seconds)

        return all_embeddings

    def ingest_pdf(
        self,
        pdf_bytes: bytes,
        filename: str,
        doc_type: str,
        api_key: str,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        progress_callback: Callable[[int, int, str], None] | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Extract, chunk (1200/200), embed in 50-chunk batches, and store a PDF manual into local ChromaDB."""
        normalized_type = doc_type.strip().upper()
        if normalized_type not in VALID_DOC_TYPES:
            raise ValueError(f"Unsupported doc_type '{doc_type}'. Must be one of {VALID_DOC_TYPES}.")

        pages = self.extract_pdf_pages(pdf_bytes)
        if not pages:
            raise ValueError(
                f"No extractable text found in '{filename}'. "
                "Ensure the PDF contains selectable text (not scanned images only)."
            )

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for page in pages:
            page_num = int(page["page_number"])
            page_chunks = self.chunk_text(page["text"], chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            for chunk_idx, chunk_str in enumerate(page_chunks):
                ids.append(self._make_chunk_id(filename, normalized_type, page_num, chunk_idx))
                documents.append(chunk_str)
                metadatas.append(
                    {
                        "filename": filename,
                        "doc_type": normalized_type,
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                    }
                )

        # Remove any stale chunks for the same filename + doc_type before upserting.
        self.delete_document(filename=filename, doc_type=normalized_type)

        embeddings = self._embed_texts(
            api_key=api_key,
            texts=documents,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=batch_size,
            progress_callback=progress_callback,
            status_callback=status_callback,
        )

        # Upsert in batches to stay well within SQLite/Chroma parameter limits.
        upsert_batch = 100
        try:
            for i in range(0, len(ids), upsert_batch):
                self._collection.upsert(
                    ids=ids[i : i + upsert_batch],
                    documents=documents[i : i + upsert_batch],
                    embeddings=embeddings[i : i + upsert_batch],
                    metadatas=metadatas[i : i + upsert_batch],
                )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                raise RuntimeError(
                    "Embedding dimension mismatch with existing ChromaDB vectors. "
                    "Click 'Clear Vector Store' in the sidebar and re-upload your PDF(s)."
                ) from exc
            raise

        return {
            "filename": filename,
            "doc_type": normalized_type,
            "pages_processed": len(pages),
            "chunks_stored": len(documents),
            "embedding_model": self.active_embedding_model,
        }

    def ingest_sample_demo_data(self, api_key: str | None = None) -> dict[str, Any]:
        """Index built-in realistic Airbus A320 ATA 32 & ATA 70 AMM/FIM & MEL sample excerpts."""
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        seen_files: set[tuple[str, str]] = set()

        for entry in SAMPLE_A320_DEMO_EXCERPTS:
            filename = str(entry["filename"])
            doc_type = str(entry["doc_type"]).upper()
            page_num = int(entry["page_number"])
            text = str(entry["text"]).strip()
            seen_files.add((filename, doc_type))

            page_chunks = self.chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            for chunk_idx, chunk_str in enumerate(page_chunks):
                ids.append(self._make_chunk_id(filename, doc_type, page_num, chunk_idx))
                documents.append(chunk_str)
                metadatas.append(
                    {
                        "filename": filename,
                        "doc_type": doc_type,
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                    }
                )

        for filename, doc_type in seen_files:
            self.delete_document(filename=filename, doc_type=doc_type)

        embeddings = self._embed_texts(
            api_key=resolved_key,
            texts=documents,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=EMBEDDING_BATCH_SIZE,
        )

        try:
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                raise RuntimeError(
                    "Embedding dimension mismatch with existing ChromaDB vectors. "
                    "Click 'Clear Vector Store' in the sidebar and try loading sample data again."
                ) from exc
            raise

        amm_fim_count = sum(1 for m in metadatas if m["doc_type"] in ("AMM", "FIM"))
        mel_count = sum(1 for m in metadatas if m["doc_type"] == "MEL")
        return {
            "files_loaded": len(seen_files),
            "amm_fim_chunks": amm_fim_count,
            "mel_chunks": mel_count,
            "total_chunks": len(documents),
            "embedding_model": self.active_embedding_model,
        }

    def list_indexed_documents(self, doc_types: list[str] | None = None) -> list[dict[str, Any]]:
        """Summarize documents currently stored in ChromaDB."""
        where_filter: dict[str, Any] | None = None
        if doc_types:
            normalized = [d.upper() for d in doc_types]
            if len(normalized) == 1:
                where_filter = {"doc_type": normalized[0]}
            else:
                where_filter = {"doc_type": {"$in": normalized}}

        result = self._collection.get(where=where_filter, include=["metadatas"])
        metadatas = result.get("metadatas") or []

        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            key = (str(meta.get("doc_type", "UNKNOWN")), str(meta.get("filename", "Unknown")))
            if key not in grouped:
                grouped[key] = {
                    "doc_type": key[0],
                    "filename": key[1],
                    "chunk_count": 0,
                    "pages": set(),
                }
            grouped[key]["chunk_count"] += 1
            if meta.get("page_number") is not None:
                grouped[key]["pages"].add(int(meta["page_number"]))

        summary: list[dict[str, Any]] = []
        for entry in grouped.values():
            summary.append(
                {
                    "doc_type": entry["doc_type"],
                    "filename": entry["filename"],
                    "chunk_count": entry["chunk_count"],
                    "page_count": len(entry["pages"]),
                }
            )

        summary.sort(key=lambda item: (item["doc_type"], item["filename"].lower()))
        return summary

    def delete_document(self, filename: str, doc_type: str) -> None:
        """Delete all chunks associated with a specific filename and document type."""
        existing = self._collection.get(
            where={"$and": [{"filename": filename}, {"doc_type": doc_type.upper()}]},
            include=[],
        )
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)

    def clear_documents(self, doc_type: str | None = None) -> None:
        """Delete all chunks (resetting the collection), or only chunks belonging to a specific doc_type."""
        if doc_type is None:
            self._chroma_client.delete_collection(name=COLLECTION_NAME)
            self._collection = self._chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            return

        existing = self._collection.get(where={"doc_type": doc_type.upper()}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)

    @staticmethod
    def expand_a320_terminology(query: str) -> str:
        """Expand common Airbus A320 ATA 32 terms with official MMEL/AMM synonyms before retrieval."""
        lower_query = (query or "").lower()
        expansions: list[str] = []

        for trigger, synonym in A320_TERMINOLOGY_EXPANSIONS.items():
            if trigger in lower_query and synonym.lower() not in lower_query:
                if synonym not in expansions:
                    expansions.append(synonym)

        if not expansions:
            return query
        return f"{query} | Airbus A320 ATA 32 synonyms: {'; '.join(expansions)}"

    def retrieve_chunks(
        self,
        query: str,
        api_key: str,
        doc_types: list[str],
        filename: str | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k semantically relevant chunks filtered by doc_type (and optional filename)."""
        normalized_types = [d.upper() for d in doc_types]

        if len(normalized_types) == 1:
            type_clause: dict[str, Any] = {"doc_type": normalized_types[0]}
        else:
            type_clause = {"doc_type": {"$in": normalized_types}}

        if filename and filename != "All Uploaded MELs":
            where_filter: dict[str, Any] = {"$and": [type_clause, {"filename": filename}]}
        else:
            where_filter = type_clause

        # Check matching chunk count first to avoid Chroma errors when n_results > available items.
        matching = self._collection.get(where=where_filter, include=[])
        available_count = len(matching.get("ids") or [])
        if available_count == 0:
            return []

        query_embedding = self._embed_texts(
            api_key=api_key,
            texts=[query],
            task_type="RETRIEVAL_QUERY",
        )[0]

        n_results = min(top_k, available_count)
        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                raise RuntimeError(
                    f"Embedding dimension mismatch with stored vectors (active model: {self.active_embedding_model}). "
                    "Click 'Clear Vector Store' in the sidebar and re-upload your PDF manuals."
                ) from exc
            raise

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[dict[str, Any]] = []
        for doc_text, meta, dist in zip(docs, metas, distances):
            similarity = max(0.0, 1.0 - float(dist)) if dist is not None else 0.0
            chunks.append(
                {
                    "text": doc_text,
                    "filename": str(meta.get("filename", "Unknown")),
                    "doc_type": str(meta.get("doc_type", "UNKNOWN")),
                    "page_number": int(meta.get("page_number", 0)),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "similarity": round(similarity, 3),
                }
            )
        return chunks

    @staticmethod
    def _format_context_blocks(chunks: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            header = (
                f"[EXCERPT {idx} | Document: {chunk['filename']} | "
                f"Type: {chunk['doc_type']} | Page: {chunk['page_number']}]"
            )
            blocks.append(f"{header}\n{chunk['text']}")
        return "\n\n---\n\n".join(blocks)

    def answer_troubleshooting_query(
        self,
        query: str,
        api_key: str,
        doc_types: list[str] | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Run strictly grounded AMM/FIM troubleshooting RAG using Gemini with auto-fallback."""
        target_types = doc_types or ["AMM", "FIM"]
        expanded_query = self.expand_a320_terminology(query)
        chunks = self.retrieve_chunks(
            query=expanded_query,
            api_key=api_key,
            doc_types=target_types,
            top_k=top_k,
        )

        if not chunks:
            return {
                "answer": (
                    "**Insufficient Documentation Uploaded:** No `AMM` or `FIM` PDF excerpts are currently "
                    "indexed in the knowledge base. Please upload at least one Airbus A320 ATA 32 AMM or FIM "
                    "PDF manual above before asking troubleshooting questions."
                ),
                "sources": [],
            }

        context_text = self._format_context_blocks(chunks)

        system_instruction = (
            "You are AeroMind MRO, a senior Airbus A320 (ATA 32 & ATA 70 — Aircraft Systems) Maintenance Troubleshooting Assistant.\n"
            "STRICT SAFETY AND GROUNDING RULES:\n"
            "1. Answer ONLY using facts explicitly stated in the provided AMM/FIM source excerpts.\n"
            "2. NEVER use outside aviation knowledge, assumptions, or unverified procedures. Do NOT invent "
            "torque values, test parameters, ECAM actions, or task numbers.\n"
            "3. Every technical statement, fault isolation step, or reference MUST include an inline citation "
            "specifying the exact Document Name, Task Number (if present in the excerpt), and Page Number "
            "(format: `[Document: <filename> | Task: <task number or N/A> | Page <page_number>]`).\n"
            "4. If the retrieved excerpts do NOT contain enough information to answer the engineer's question, "
            "you MUST explicitly refuse to answer, state that the required data is missing from the uploaded "
            "manuals, and specify what manual section or task would be needed.\n"
            "5. Structure valid answers cleanly with: **Fault / Symptom Assessment**, "
            "**Troubleshooting / Isolation Steps**, and **Referenced Manual Citations**."
        )

        user_prompt = (
            f"Aircraft: Airbus A320\n"
            f"System: ATA 32 & ATA 70 - Aircraft Systems\n"
            f"Engineer Query / ECAM Warning:\n{query}\n\n"
            f"RETRIEVED MANUAL EXCERPTS:\n{context_text}"
        )

        client = self._get_genai_client(api_key)
        response = self._generate_content_with_fallback(
            client=client,
            api_key=api_key,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
            ),
        )

        answer_text = (response.text or "").strip()
        if not answer_text:
            answer_text = "Unable to generate a response from the retrieved excerpts. Please retry."

        return {
            "answer": answer_text,
            "sources": chunks,
        }

    def evaluate_mel_dispatch(
        self,
        component: str,
        flight_condition: str,
        api_key: str,
        additional_context: str = "",
        selected_mel_filename: str | None = None,
        top_k: int = MEL_TOP_K,
    ) -> dict[str, Any]:
        """Evaluate MEL Go / Go-If / No-Go dispatch strictly against uploaded MEL PDF chunks."""
        expanded_component = self.expand_a320_terminology(
            f"{component} {additional_context}".strip()
        )
        search_query = (
            f"Airbus A320 ATA 32 Landing Gear MMEL MEL dispatch relief for inoperative {expanded_component}. "
            f"Condition: {flight_condition}. Repair interval category (M) maintenance (O) operational procedures remarks."
        ).strip()

        chunks = self.retrieve_chunks(
            query=search_query,
            api_key=api_key,
            doc_types=["MEL"],
            filename=selected_mel_filename,
            top_k=top_k,
        )

        if not chunks:
            fallback = MELDecision(
                status="INSUFFICIENT_DATA",
                mel_item_number="Not found",
                repair_category="N/A",
                repair_interval_details="No MEL PDF indexed.",
                dispatch_summary=(
                    "No MEL PDF document is currently indexed in ChromaDB (filtered by doc_type == 'MEL'). "
                    "Upload an Airbus A320 ATA 32 MEL PDF first to run dispatch evaluation."
                ),
                condition_impact="Unable to evaluate runway/flight condition without an uploaded MEL.",
                maintenance_procedures=[],
                operational_procedures=[],
                citations=[],
            )
            return {"decision": fallback.model_dump(), "sources": []}

        context_text = self._format_context_blocks(chunks)

        system_instruction = (
            "You are an Airbus A320 ATA 32 (Landing Gear) Minimum Equipment List (MEL) Dispatch Evaluator.\n"
            "STRICT SAFETY AND GROUNDING RULES:\n"
            "1. Base your entire evaluation EXCLUSIVELY on the provided MEL PDF excerpts.\n"
            "2. NEVER fabricate MEL relief, repair categories, (M) maintenance steps, or (O) operational procedures.\n"
            "3. Carefully check how the specified Runway / Flight Condition (Dry Runway, Wet / Contaminated Runway, "
            "or Night / Low Visibility) affects dispatch eligibility under the retrieved MEL text:\n"
            "   - Return 'NO-GO' if the MEL prohibits dispatch for the component or under the specified condition.\n"
            "   - Return 'GO-IF' if dispatch is permitted ONLY when specific provisos, (M) maintenance procedures, "
            "(O) operational procedures, or operational limitations are complied with.\n"
            "   - Return 'GO' only if unconditional dispatch is explicitly permitted by the MEL text.\n"
            "   - Return 'INSUFFICIENT_DATA' if the uploaded MEL excerpts do not contain an entry for this component.\n"
            "4. Clearly separate (M) Maintenance Procedures from (O) Operational Procedures.\n"
            "5. Always cite the exact Document Filename, MEL Item Number, and Page Number from the excerpts."
        )

        user_prompt = (
            f"Aircraft: Airbus A320 | System: ATA 32 Landing Gear\n"
            f"Inoperative Component: {component}\n"
            f"Runway / Flight Condition: {flight_condition}\n"
            f"Additional Remarks / Quantity Inoperative: {additional_context or 'None specified'}\n\n"
            f"RETRIEVED MEL EXCERPTS:\n{context_text}"
        )

        client = self._get_genai_client(api_key)
        response = self._generate_content_with_fallback(
            client=client,
            api_key=api_key,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=MELDecision,
            ),
        )

        parsed_obj = getattr(response, "parsed", None)
        if isinstance(parsed_obj, MELDecision):
            decision = parsed_obj
        else:
            raw_json = (response.text or "{}").strip()
            decision = MELDecision.model_validate(json.loads(raw_json))

        return {
            "decision": decision.model_dump(),
            "sources": chunks,
        }
