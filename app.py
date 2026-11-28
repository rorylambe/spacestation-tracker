import asyncio
from functools import cached_property
import uuid

import requests
import streamlit as st
from google import genai
from google.adk import Workflow, Agent, Event
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import SecretStr

GEMINI_MODEL = "gemini-3.5-flash-lite" # "gemini-3.8-flash"


# ---------------------------------------------------------
# 1. Tool: Fetch current ISS location
# ---------------------------------------------------------
def get_iss_location() -> dict:
    """Fetches the current geographic location of the International Space Station (ISS).

    Returns:
        dict: A dictionary containing latitude, longitude, altitude (km),
              velocity (km/h), and visibility, or an error message.
    """
    url = "https://api.wheretheiss.at/v1/satellites/25544"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status() # raises an HTTPError if there is one, eg, 404 or 500
        data = response.json()
        return {
            "status": "success",
            "latitude": round(data["latitude"], 4),
            "longitude": round(data["longitude"], 4),
            "altitude_km": round(data["altitude"], 2),
            "velocity_kmh": round(data["velocity"], 2),
            "visibility": data["visibility"],
        }
    except requests.RequestException as e:
        return {"status": "error", "message": f"Failed to fetch ISS data: {e}"}


# ---------------------------------------------------------
# 2. BYOK Model Wrapper: Injects the user's API key per request
# ---------------------------------------------------------
class UserKeyGemini(Gemini):
    """Gemini adapter that authenticates using a user-supplied API key."""

    api_key: SecretStr

    @cached_property
    def api_client(self) -> genai.Client:
        return genai.Client(api_key=self.api_key.get_secret_value())


# ---------------------------------------------------------
# 3. Build & Run the ADK 2.x Cyclic Workflow Graph
# ---------------------------------------------------------
async def run_iss_graph(user_api_key: SecretStr, user_prompt: str) -> tuple[str, list[str]]:
    model = UserKeyGemini(model=GEMINI_MODEL, api_key=user_api_key)

    # Node 1: Search Agent
    search_agent = Agent(
        name="search_agent",
        model=model,
        description="Fetches live ISS telemetry.", # other agents read this
        instruction=(
            "You are a space telemetry search agent. "
            "Review any prior verifier feedback: {verification_feedback}\n" # the agents can write notes to the shared session state notepad and put them in where there's curly brackets
            "Call `get_iss_location` to retrieve the latest ISS coordinates and "
            "summarize the raw telemetry (latitude, longitude, altitude_km, velocity_kmh, visibility)."
        ),
        tools=[get_iss_location],
        output_key="iss_draft", # where the answer is stored. a later agent could read this also.
    )

    # Node 2: Verifier Agent
    verifier_agent = Agent(
        name="verifier_agent",
        model=model,
        description="Verifies ISS telemetry validity.",
        instruction=(
            "You are a strict data verifier. Inspect the search agent's draft:\n"
            "{iss_draft}\n\n"
            "Check that:\n"
            "1. There is no API error.\n"
            "2. Latitude is a number between -90 and 90.\n"
            "3. Longitude is a number between -180 and 180.\n"
            "4. Altitude and velocity are positive numbers.\n\n"
            "If ALL checks pass, start your response with 'APPROVED'.\n"
            "If ANY check fails, start your response with 'FAILED:' followed by "
            "what is missing or invalid so the search agent can retry."
        ),
        output_key="verification_feedback",
    )

    # Node 3: Deterministic Decision Gate (0 LLM tokens)
    attempts = {"count": 0}
    max_attempts = 3

    def decision_gate(node_input) -> Event:
        attempts["count"] += 1
        verdict = str(node_input or "").strip().upper()

        if verdict.startswith("APPROVED") or attempts["count"] >= max_attempts:
            return Event(route="DONE")
        return Event(route="RETRY")

    # Node 4: Final Output Agent
    output_agent = Agent(
        name="output_agent",
        model=model,
        description="Formats the verified ISS location for the end user.",
        instruction=(
            "Present the verified ISS location clearly and concisely to the user "
            "based on this verified data:\n{iss_draft}\n\n"
            "Include latitude, longitude, altitude (km), speed (km/h), and visibility."
        ),
    )

    # Graph Definition: Explicit edges + conditional back-edge for retries
    root_workflow = Workflow(
        name="iss_cyclic_workflow",
        edges=[
            ("START", search_agent, verifier_agent, decision_gate),
            (
                decision_gate,
                {
                    "RETRY": search_agent,  # Back-edge: loops back on failure
                    "DONE": output_agent,   # Forward edge: exits to output
                },
            ),
        ],
    )

    # Ephemeral session with initialized state keys
    app_name = "iss_tracker_workflow_app"
    user_id = f"user_{uuid.uuid4().hex[:8]}"
    session_id = f"session_{uuid.uuid4().hex[:8]}"

    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state={
            "iss_draft": "",
            "verification_feedback": "None yet (first attempt).",
        },
    )

    runner = Runner(
        agent=root_workflow,
        app_name=app_name,
        session_service=session_service,
    )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=user_prompt)],
    )

    final_response = ""
    trace: list[str] = []

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.content and event.content.parts:
            text = "".join(part.text for part in event.content.parts if part.text).strip()
            if text:
                trace.append(f"**`{event.author}`**: {text}")
            if event.author == "output_agent" and event.is_final_response():
                final_response = text

    return final_response, trace

# ---------------------------------------------------------
# 4. Streamlit Web UI
# ---------------------------------------------------------
st.set_page_config(page_title="ISS Multi-Agent Tracker", page_icon="🛰️")
st.title("🛰️ Live ISS Tracker")
st.markdown(
    "This app gets the current location of the International Space Station. " 
    "It uses a small team of AI agents connected in a **graph workflow** built with Google's Agent Development Kit (ADK 2.x).\n\n"

"**How the graph works**\n\n"

"- **Search agent:** calls a live API to fetch the ISS's current latitude, longitude, altitude, speed and visibility.\n"
"- **Verifier agent:** checks the data is valid (no API error, coordinates in range, positive altitude and speed). It replies `APPROVED` or `FAILED` and gives reasons.\n"
"- **Decision gate:** a Python function (using no AI) that reads the verdict. If the data is approved it moves on. If not, it sends the verifier's feedback back to the search agent to try again.\n"
"- **Output agent:** turns the data into a clear answer. "

"The loop from the decision gate back to the search agent makes the workflow **cyclic**. The AI agents fetch and judge, but the routing is decided by ordinary code, so the app always follows the same predictable path."
)

st.write(
    "Enter your own [Google AI Studio API key](https://aistudio.google.com/apikey) "
    "below. Your key is used only in memory for this request."
)

api_key = st.text_input("Gemini API Key", type="password", placeholder="AIza...")
prompt = st.text_input("Ask the agent:", value="Where is the space station right now?")

if st.button("Locate ISS", type="primary"):
    if not api_key.strip():
        st.warning("Please enter your Gemini API key first.")
    else:
        with st.spinner("Running Search → Verifier → Decision Gate → Output..."):
            try:
                reply, trace = asyncio.run(run_iss_graph(api_key.strip(), prompt))
                st.success("Verified location retrieved!")
                st.markdown(reply)

                with st.expander("View Agent Graph Trace"):
                    for step in trace:
                        st.markdown(step)
            except Exception as e:
                st.error(f"Error running workflow: {e}")