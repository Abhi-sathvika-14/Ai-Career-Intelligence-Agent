# AI Career Intelligence & Job Matching Agent

## Project Overview

An agentic career-analysis prototype that compares a candidate's resume with a
target job description. It returns structured candidate and job profiles, an
explainable match result, skill-gap priorities, learning recommendations, and
interview preparation.

The application uses a multi-agent LangGraph workflow rather than one
monolithic model call. Resume, career, and job-posting analysis use structured
OpenAI chat-model output when run with a configured API key. Matching, skill-gap
calculation, interview question generation, and local RAG retrieval use
deterministic application logic.

## Features

- **Resume Analyzer Agent** — extracts candidate skills, experience, projects,
  education, and other resume details into a Pydantic model.
- **Career Analysis Agent** — structures role requirements from a job
  description.
- **Job Research Agent** — structures company, role, location, experience,
  skills, technologies, and other details from the supplied posting.
- **Job Matching Agent** — compares structured candidate and job profiles and
  reports a score, matches, gaps, strengths, and recommendations.
- **Skill Gap Agent** — identifies missing required/preferred skills and
  technologies, prioritizes gaps, and creates learning recommendations.
- **Interview Preparation Agent** — creates technical, HR, project, and skill
  gap questions using candidate, job, and retrieved knowledge.
- **Supervisor / LangGraph orchestration** — runs the analysis stages and
  routes on the match score while continuing through skill-gap and interview
  preparation.
- **Local RAG retrieval** — searches a small interview knowledge base using
  keyword retrieval or optional local semantic embeddings.
- **MCP tools** — exposes local knowledge retrieval, resume analysis, job
  matching, and skill-gap calculation through the MCP Python SDK.
- **FastAPI REST API** — provides individual agent endpoints and a unified
  workflow endpoint.
- **Responsive, accessible frontend** — plain HTML, CSS, and JavaScript with
  input guidance, validation, score meters, and safe text rendering.
- **Deterministic/local tests** — unit tests use fixed data and fake models;
  they do not require a paid model call.
- **Validation and safe errors** — rejects blank inputs and avoids returning
  internal exception details in generic server-error responses.

## Architecture

The frontend submits one request to the unified workflow endpoint. The API also
offers individual endpoints for direct agent operations.

```mermaid
flowchart TD
    Browser["Responsive HTML / CSS / JavaScript frontend"]
    API["FastAPI REST API"]
    WorkflowAPI["Workflow API<br/>POST /api/v1/workflow/run"]
    OtherAPI["Six individual agent endpoints"]
    Supervisor["Supervisor / LangGraph"]
    Validate["Input validation"]
    Resume["Resume Analyzer"]
    Career["Career Analysis"]
    Research["Job Research"]
    Match["Job Matching"]
    Route{"Match score"}
    SkillGap["Skill Gap"]
    RAG["RAG Retrieval"]
    Interview["Interview Agent"]
    Finalize["Finalize workflow"]

    Browser -->|"POST /api/v1/workflow/run"| API
    API --> WorkflowAPI
    API --> OtherAPI
    WorkflowAPI --> Supervisor
    Supervisor --> Validate --> Resume --> Career --> Research --> Match --> Route
    Route -->|">= 70: STRONG_MATCH"| SkillGap
    Route -->|"< 70: NEEDS_IMPROVEMENT"| SkillGap
    SkillGap --> RAG --> Interview --> Finalize --> End["END"]

    Knowledge[("data/interview_knowledge.json")]
    RetrieverChoice{"RAG_RETRIEVER"}
    Keyword["Keyword Retriever"]
    Semantic["Semantic Retriever"]
    Embedder["Local sentence-transformers model"]
    VectorStore[("InMemoryVectorStore")]
    RAG --> RetrieverChoice
    RetrieverChoice -->|keyword| Keyword
    RetrieverChoice -->|semantic| Semantic
    Knowledge --> Keyword
    Knowledge --> Semantic
    Semantic --> Embedder
    Semantic --> VectorStore

    MCPClient["MCP client"]
    MCPServer["Local MCP server"]
    MCPTools["retrieve_knowledge<br/>analyze_resume<br/>match_job<br/>calculate_skill_gap"]
    Interview -. "optional INTERVIEW_RAG_MODE=mcp" .-> MCPClient
    MCPClient --> MCPServer --> MCPTools
```

In the workflow, both routing decisions continue into skill-gap analysis,
knowledge retrieval, and interview preparation. The MCP server is a separate
local tool interface; MCP mode is an optional retrieval path for the Interview
Agent.

## Agent responsibilities

| Agent | Responsibility |
| --- | --- |
| Resume Analyzer | Extract a structured candidate profile from resume text. |
| Career Analysis | Extract role requirements from the supplied job description. |
| Job Research | Structure information from the supplied job posting. |
| Job Matching | Compare candidate and job profiles and calculate a match score. |
| Skill Gap | Identify missing requirements and prioritize learning needs. |
| Interview Agent | Generate interview questions and use retrieved interview knowledge. |
| Supervisor | Orchestrate the stages, route on match score, and assemble the result. |

## Workflow

```text
START
  -> Input Validation
  -> Resume Analyzer
  -> Career Analysis
  -> Job Research
  -> Job Matching
  -> Supervisor Routing
  -> Skill Gap
  -> RAG Retrieval
  -> Interview Agent
  -> Finalize
  -> END
```

The Supervisor routes on `job_match.overall_match_score`:

- `>= 70` → `STRONG_MATCH`
- `< 70` → `NEEDS_IMPROVEMENT`

Both routes continue through the same skill-gap, RAG, and interview stages.
The score and routing are part of the current application logic; the README
does not imply a route skips later preparation.

## RAG retrieval

The Interview Agent retrieves from the local JSON knowledge base at
`data/interview_knowledge.json`. It currently contains ten technical and
career-development topics: Python, Object-Oriented Programming, Django, SQL,
REST APIs, Git, Data Structures, Machine Learning, Generative AI, and FastAPI.

The retrievers implement a shared interface:

- `RAG_RETRIEVER=keyword` is the default. It uses local token-frequency
  vectors and cosine similarity with deterministic ordering.
- `RAG_RETRIEVER=semantic` uses the local
  `sentence-transformers/all-MiniLM-L6-v2` model and an in-memory vector store.
  The model loader is local-files-only; model files must already be available
  in the local cache or at the configured path.
- If semantic setup fails, the retriever logs the reason and falls back to
  keyword retrieval.

`RAG_EMBEDDING_MODEL` can select a local model path. There is no external paid
embedding service or persistent vector database, and this implementation does
not claim production-scale vector search. Tests use fixed embedding fixtures
for deterministic semantic-retriever coverage.

## MCP

The local MCP server exposes four tools:

- `retrieve_knowledge`
- `analyze_resume`
- `match_job`
- `calculate_skill_gap`

The handlers delegate to the application's existing local tools. The MCP
client supports the local server over stdio and can also be constructed with an
in-memory MCP server for local use and testing. Set
`INTERVIEW_RAG_MODE=mcp` to have the Interview Agent request retrieval through
the MCP client; its default is `direct`. If MCP retrieval fails, the agent
logs the failure and falls back to the configured direct retriever. This is a
local integration, not an externally hosted MCP service.

## REST API

The frontend uses only `POST /api/v1/workflow/run` for analysis. The API also
provides these individual operations:

| Method | Path |
| --- | --- |
| POST | `/api/v1/resume/analyze` |
| POST | `/api/v1/career/analyze` |
| POST | `/api/v1/job/research` |
| POST | `/api/v1/job/match` |
| POST | `/api/v1/skill-gap` |
| POST | `/api/v1/interview/prepare` |
| POST | `/api/v1/workflow/run` |
| GET | `/` |
| GET | `/health` |
| GET | `/openapi.json` |

FastAPI's interactive API documentation is also available at `/docs` while the
backend is running. The API validates required text and structured inputs;
unexpected server errors return a generic message rather than an exception
trace. Local frontend CORS is configured for `http://127.0.0.1:5500`.

## Technology stack

The following versions were installed in the verified project virtual
environment. Most package entries in `requirements.txt` are not version-pinned,
so a fresh install may resolve different versions.

| Area | Technology | Verified version |
| --- | --- | --- |
| Runtime | Python | 3.13.15 |
| Backend | FastAPI | 0.165.0 |
| Backend server | Uvicorn | 0.55.0 |
| Data models | Pydantic | 2.14.4 |
| Orchestration | LangGraph | 1.2.24 |
| LLM framework | LangChain | 1.5.2 |
| LLM framework | LangChain Core | 1.8.5 |
| LLM integrations | LangChain Community | 0.4.2 |
| OpenAI integration | LangChain OpenAI | 1.8.5 |
| Configuration | python-dotenv | 1.2.4 |
| Local embeddings | sentence-transformers | 5.7.0 |
| Tool protocol | MCP Python SDK | 2.3.0 |
| Tests | pytest | 9.2.0 |
| Frontend | HTML5, CSS3, JavaScript, Fetch API | Browser-provided |

The browser UI has no frontend framework or external UI-library dependency.
Uvicorn provides the ASGI server, and pytest runs the test suite.

## Project structure

```text
ai-career-agent/
├── app/
│   ├── agents/
│   │   ├── career_agent.py
│   │   ├── interview_agent.py
│   │   ├── job_matching_agent.py
│   │   ├── job_research_agent.py
│   │   ├── resume_analyzer_agent.py
│   │   └── skill_gap_agent.py
│   ├── api/
│   │   ├── routes/
│   │   ├── main.py
│   │   └── validation.py
│   ├── graph/
│   ├── mcp/
│   ├── rag/
│   └── tools/
├── data/
│   └── interview_knowledge.json
├── frontend/
│   ├── css/
│   ├── js/
│   └── index.html
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

The working tree contains empty `app/models/` and `app/services/` placeholders;
Git does not track empty directories, so they are omitted from the project
tree. The local `.env` file and `.venv/` directory are intentionally excluded
from Git.

## Setup on Windows

### Clone the repository

Replace the placeholder with the repository URL after it has been published:

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd ai-career-agent
```

### Create and activate the virtual environment

The current environment was verified with Python 3.13.15.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configure environment variables

The OpenAI-backed Resume Analyzer, Career Analysis, and Job Research Agents
read `OPENAI_API_KEY` from the project-root `.env` file using `python-dotenv`.
Do not commit this file. Create it locally if you want to run the live
LLM-backed analysis:

```dotenv
OPENAI_API_KEY=replace_with_your_own_key
OPENAI_MODEL=gpt-4o-mini
```

The model defaults to `gpt-4o-mini` if `OPENAI_MODEL` is omitted. Live calls to
the configured OpenAI model may incur provider charges. Deterministic unit
tests inject fake models and do not require this key.

RAG and interview retrieval modes are read from the backend process
environment. In PowerShell, set them before starting the backend if you want
to override their defaults:

```powershell
$env:RAG_RETRIEVER = "keyword"       # keyword (default) or semantic
$env:INTERVIEW_RAG_MODE = "direct"   # direct (default) or mcp
# Optional local model directory for semantic retrieval:
$env:RAG_EMBEDDING_MODEL = "C:\models\all-MiniLM-L6-v2"
```

Semantic retrieval will not download a model at runtime. Make the model files
available locally before selecting `semantic`.
The default `RAG_EMBEDDING_MODEL` value is
`sentence-transformers/all-MiniLM-L6-v2`.

## Run the backend

From the project root, with the virtual environment active:

```powershell
python -m uvicorn app.api.main:app --reload
```

The verified local API URL is `http://127.0.0.1:8000`. Health can be checked at
`http://127.0.0.1:8000/health`.

## Run the frontend

In a second PowerShell terminal, from the project root:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`. This origin matches the API's configured
development CORS allowance.

## Testing

Run the offline test suite with the live OpenAI integration test disabled:

```powershell
$env:ALLOW_OPENAI_INTEGRATION_TEST = "0"
python -m pytest -q
```

The live integration test is enabled only when both `OPENAI_API_KEY` is
configured and `ALLOW_OPENAI_INTEGRATION_TEST` is set to `1`.

Focused API and RAG checks can also be run separately:

```powershell
python -m pytest -q tests/test_api.py tests/test_resume_api.py tests/test_career_api.py tests/test_job_research_api.py tests/test_job_matching_api.py tests/test_skill_gap_api.py tests/test_interview_api.py tests/test_workflow_api.py
python -m pytest -q tests/test_rag.py
```

The last focused verification completed 33 API tests and 20 RAG tests
(including four passing API subtests), with no assertion failures. Python
compilation, `pip check`, frontend JavaScript syntax, HTML parsing, and browser
CSS parsing also passed.

On the verification machine, Windows Application Control blocked native
dependencies during broader runtime checks:

- `ormsgpack` was blocked during full-suite collection, so the complete suite
  stopped with 12 collection errors. Supervisor, agent, and MCP runtime tests
  could not be executed in that run.
- A cached semantic-model initialization test was blocked when
  `regex._regex` could not load. The other 20 RAG tests passed when that single
  model-initialization test was excluded.

These are environment limitations, not passing full-suite results. Do not
disable or bypass Windows Application Control to run the tests.

## Security

- `.env` and `.venv/` are excluded by `.gitignore`.
- No API key is included in this README or required by the deterministic test
  path. Keep any local provider key in the ignored `.env` file.
- The frontend renders workflow values through DOM text APIs rather than
  inserting API-provided HTML.
- Browser verification confirmed malicious HTML is displayed as text.
- The API's generic 500 response does not return internal exception details.
- No paid API calls were made during the documented development and test
  verification. Configuring and invoking the optional OpenAI-backed runtime
  path can incur provider charges.

## Screenshots and demo

Screenshots can be added here after the final local demo.

## Limitations

- Windows Application Control prevented some LangGraph and semantic-model
  runtime checks in the verified environment.
- The local semantic model could not initialize because a required native DLL
  was blocked.
- Full agent, Supervisor, and MCP runtime verification remains
  environment-limited.
- This is a local-development prototype. It does not include production-scale
  deployment infrastructure, persistent vector storage, authentication, or
  job-board integrations.
- Deterministic/local tests do not require a paid LLM API; live
  OpenAI-backed analysis does require a configured API key and may incur
  charges.

## Future enhancements

- Add persistent storage and a production vector database.
- Add authentication and user-specific saved analyses.
- Integrate job-board and application-tracking services.
- Add background processing, deployment automation, and operational
  monitoring.
- Expand analytics and support for additional model providers.

## Project status

**Status: Local-development application prototype.**

The project includes a responsive frontend, FastAPI backend, multi-agent
LangGraph workflow, local RAG retrieval, and MCP tool integration. API and
local RAG checks passed in the verified environment, while Windows
Application Control limited full workflow, MCP, and cached semantic-model
runtime testing. The project is not represented as a production deployment.
