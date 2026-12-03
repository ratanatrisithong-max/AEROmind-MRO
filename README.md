# AeroMind MRO (Initial Prototype)

**Airbus A320-214 (Reg: HS-TXA) — ATA 32 Landing Gear Maintenance Decision Support MVP**

> **⚠️ SAFETY DISCLAIMER:** PROTOTYPE DECISION SUPPORT ONLY — Not approved for operational aircraft release. Always verify all troubleshooting steps, MEL deferrals, and component life limits against certified Airbus AMM, FIM, and MEL documentation.

---

## Architecture Overview

AeroMind MRO is a modular, single-developer Python + Streamlit web application combining **local vector search (ChromaDB)**, **Gemini AI (`google-genai` SDK)**, and **local SQLite persistence** into three line-maintenance workflows:

```text
.
├── app.py                              # Streamlit UI (safety & aircraft status banners, sidebar config, 3 tabs)
├── rag_engine.py                       # PDF extraction (PyMuPDF), ChromaDB vector store, Gemini LLM & embeddings
├── database.py                         # SQLite persistence (aeromind_mvp.db) for aircraft FH/FC and ATA 32 LLPs
├── requirements.txt                    # Python package dependencies
├── .env.example                        # Template for teammate Gemini API key configuration
├── .gitignore                          # Excludes .env, venvs, local DBs, ChromaDB, and proprietary PDF manuals
└── README.md                           # Architecture, setup, and teammate onboarding guide
```

### AI & Retrieval Stack (`rag_engine.py`)
- **LLM:** `gemini-3.5-flash-lite` with automatic fallback discovery via `client.models.list()` (selects any available `generateContent` model if the primary model returns `404 NOT_FOUND`).
- **Embeddings:** `gemini-embedding-001` with automatic `embedContent` fallback discovery via `client.models.list()`.
- **Large-Manual Indexing:** Extracts selectable PDF text page-by-page (`1,200`-char chunks / `200`-char overlap), sends up to **50 chunks per batch** with 2-second inter-batch pacing and automatic 3× 40-second retry backoff on `429 RESOURCE_EXHAUSTED` Free Tier rate limits.
- **Local Vector Store:** Persistent ChromaDB (`chroma_db/`) tagging every chunk with `filename`, `doc_type` (`AMM`, `FIM`, or `MEL`), and `page_number` metadata.

---

## Core Modules (3 Functional Tabs)

### 1. 🔍 AI Troubleshooting (`AMM` / `FIM` Search)
- **Manual Ingestion:** Upload one or more Airbus A320 PDF manuals tagged as `AMM` or `FIM` with live batch progress reporting.
- **Strict Grounding & Citations:** Answers strictly from retrieved manual excerpts, citing exact **Document Name, Task Number (if present), and Page Number**, and explicitly refuses to answer when required data is absent.
- **Quick-Fill ECAM Presets:** One-click buttons above the chat input (`ENG 1 OIL TANK LOCATION`, `BRAKES ANTI SKID/NWS FAULT`, `TRAS / THRUST REVERSER FAULT`).
- **Traceability & Job Card Output:** Collapsible **View Source Excerpts** under every answer plus an expandable **Generate Maintenance Job Card** panel producing a copyable/downloadable Work Order with Aircraft Reg, Fleet TSN/CSN, UTC timestamp, and AME Signature fields.

### 2. 📋 MEL Go / No-Go Checker
- **Dedicated MEL Store:** Upload and filter strictly against `MEL` / `MMEL` PDFs (`doc_type == "MEL"`) with 15-chunk retrieval (`top_k = 15`) to capture multi-page tables and `(M)`/`(O)` remarks.
- **Airbus A320 Domain Expansion:** Automatically expands engineering synonyms prior to vector lookup (e.g., `Normal Braking` → `Green Braking System`, `Alternate Braking` → `Yellow Braking System`, `Anti-Skid` → `BSCU Channel Tachometer`, `Brake Temp` → `BTMU`).
- **Structured Dispatch Output:** Color-coded **`GO`** / **`GO-IF (Conditional)`** / **`NO-GO`** banner, Quick-Fill presets (`Green Braking`, `Yellow Braking`, `BSCU Channel`, `Brake Temp`), side-by-side **(M) Maintenance Procedures** and **(O) Operational Procedures**, exact MEL item/page citations, automatic **UTC Repair Expiration Date** calculator (`Cat B: +3d`, `Cat C: +10d`, `Cat D: +120d`, excluding day of discovery), and a copyable **Aircraft Tech Log Deferral Entry**.

### 3. 📊 LLP & Cycle Tracker (ATA 32)
- **Live SQLite Persistence:** Automatically initializes and seeds `aeromind_mvp.db` on first run with airframe totals for **Airbus A320-214 (Reg: HS-TXA)** synced to the top Aircraft Status Banner plus 5 realistic ATA 32 Life Limited Parts (`C20581000`, `D23589000`, `201532001`, `32-11-450`, `32-40-112`).
- **Interactive Health Dashboard:** 3 KPI cards (Total Tracked Parts, Critical Alerts `>90%`, Warning Alerts `75–90%`), a color-coded Plotly horizontal **Remaining Useful Life (RUL %)** bar chart with Critical (`10% RUL`) and Warning (`25% RUL`) threshold markers, and a compact utilization table.
- **Flight Simulation:** Logging `+Flight Hours` and `+Flight Cycles` atomically updates both the airframe banner and all tracked LLP components immediately.

---

## Setup Instructions (For Developers & Teammates)

### Prerequisites
- Python **3.11+** (tested on Python 3.12)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Clone the Repository

```bash
git clone <your-github-repo-url>
cd <repo-folder>
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Your Local `.env` File

Each teammate must create their own local `.env` file from `.env.example` (never commit `.env` to Git):

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and replace the placeholder with your own Gemini API key:

```env
GEMINI_API_KEY="AIzaSyYourActualKeyHere"
```

> **Tip:** `app.py` automatically loads `GEMINI_API_KEY` from `.env` on startup so you don't need to re-enter it on page refresh. You can also override or save a key directly from the sidebar at runtime.

### 4. Run the Application

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Git Hygiene & Excluded Local Files

To protect API credentials, keep the repository lightweight, and avoid committing proprietary aircraft manuals, `.gitignore` automatically excludes:
- `.env` (personal API keys)
- `.venv/`, `venv/`, `__pycache__/`, `*.pyc`
- `*.db`, `*.sqlite3`, `chroma_db/` (recreated automatically at runtime)
- All `*.pdf` files **except** `AeroMind_MRO_Instruction_Manual.pdf`
