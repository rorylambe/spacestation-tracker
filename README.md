# 🛰️ Live ISS Tracker: ADK 2.x Multi-Agent Workflow Graph

Click [here](https://spacestation-tracker.streamlit.app) to use the ISS Tracker Streamlit web app.

I developed this while learning about graph-based multi-agent workflows.

The Streamlit web app provides the current coordinates of the International Space Station. It uses a small team of AI agents connected in a **cyclic graph workflow** built with Google's [Agent Development Kit (ADK) 2.x](https://adk.dev/).

It's an example of combining AI agents with **deterministic routing**. Separate agents fetch and verify data, and ordinary Python code decides how the workflow proceeds.

## How it works

```mermaid
flowchart LR
    START([START]) --> S[Search agent]
    S --> V[Verifier agent]
    V --> G{Decision gate}
    G -- RETRY --> S
    G -- DONE --> O[Output agent]
```

| Node | Type | Role |
|---|---|---|
| **Search agent** | LLM agent + tool | Calls the [Where the ISS at?](https://wheretheiss.at/) API to fetch live latitude, longitude, altitude, velocity and visibility. Saves its summary to session state as `iss_draft`. |
| **Verifier agent** | LLM agent | Checks the draft: no API error, latitude in [-90, 90], longitude in [-180, 180], positive altitude and velocity. Replies `APPROVED` or `FAILED: <reason>`, saved as `verification_feedback`. |
| **Decision gate** | Python function (no LLM) | Reads the verdict and returns `Event(route="DONE")` or `Event(route="RETRY")`. Allows a maximum of 3 attempts. |
| **Output agent** | LLM agent | Formats the checked telemetry into a clear answer for the user. |

### Design notes

- **Cyclic graph:** the `RETRY` edge loops back to the search agent, which reads the verifier's feedback from session state on its next attempt.
- **Deterministic control flow:** routing is decided by a plain Python function rather than an LLM, so the path through the graph is predictable and uses no tokens.
- **Shared session state:** agents communicate through `output_key` (writing) and `{placeholder}` templates in their instructions (reading).
- **Bring your own key (BYOK):** a custom `UserKeyGemini` model class builds a `genai.Client` from the user's own API key. The key is stored as a Pydantic `SecretStr`, so it's hidden in logs and printouts, and it's held in memory only for the duration of the request.

## Getting started

### Prerequisites

- Python 3.10+ (developed on 3.13)
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### Installation

```bash
git clone https://github.com/rorylambe/spacestation-tracker.git
cd spacestation-tracker
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Paste your Gemini API key, click **Locate ISS**, and expand **View Agent Graph Trace** to see each agent's contribution.

## Project structure

```
.
├── app.py             # Tool, BYOK model wrapper, workflow graph and Streamlit UI
├── requirements.txt   # Python dependencies
└── .gitignore
```

## Changing the AI model

- The AI model that is used can be changed in the code by altering the GEMINI_MODEL constant.
- When I was testing, I sometimes encountered an error indicating the model was experiencing a spike in traffic, causing the app to break. Alternative models are available [here](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/google-models).

## Acknowledgements

- ISS telemetry: [wheretheiss.at API](https://wheretheiss.at/w/developer)
- Agent framework: [Google Agent Development Kit](https://adk.dev/)
