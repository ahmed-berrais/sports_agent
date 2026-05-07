# Sports Agent — Fitness Coach with LLM Routing and RAG

A conversational fitness coach that classifies user messages in real time and routes them through different processing pipelines — fitness questions hit a RAG-powered knowledge base, casual messages go through a lightweight conversational path. The agent also automatically detects and stores user data (weight, height, fitness goals) using tool calls.

Built with LangGraph for graph-based orchestration, FAISS + Cohere for retrieval, and a Flask API with a web UI.

---

## How It Works

The core idea: not every message needs the same treatment. Asking "what's a good push/pull/legs split?" is fundamentally different from saying "hey, how's it going?" — so I built the graph to classify first, then route.

### Message Classification (LLM-as-Router)
The first node in the graph is an LLM call that classifies the user's message into one of two categories:
- `rag` — fitness, health, nutrition, workouts, or personal data (weight, height, goals)
- `simple` — greetings, small talk, general questions, casual conversation

The classification prompt is minimal — the model returns just the word `rag` or `simple`, nothing else. This determines which path the message takes through the graph.

### RAG Path
Fitness-related messages go through FAISS similarity search against `DiSports.txt` — a knowledge base covering exercise splits (PPL, upper/lower, full-body), nutrition plans (bulking, cutting, maintenance), cardiovascular/strength/endurance training, and health recommendations.

The retrieved chunks get injected into a system prompt that positions the agent as a fitness coach. The prompt also includes the user's stored profile data (weight, height, goals) so recommendations stay personalized.

### Simple Path
Casual messages skip RAG entirely and go straight to the LLM with a basic "helpful assistant" system prompt. No need to search a fitness knowledge base when someone says hello.

### Tool Dispatch (Memory)
After the LLM responds, a router checks if the model called the `remember` tool. The agent detects when users provide personal data and stores it:
- `"I weigh 80kg"` → `remember("weight", "80kg")`
- `"My goal is to lose fat"` → `remember("goal", "lose fat")`
- `"I'm 183cm tall"` → `remember("height", "183cm")`

This data persists across the conversation and gets fed back into the RAG prompt context.

---

## Architecture

```
User Message
     │
     ▼
┌──────────────┐
│ add_message  │ ← Entry point
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   routes()   │ ← LLM classifies: "rag" or "simple"
└──┬───────┬───┘
   │       │
   ▼       ▼
┌─────┐  ┌────────┐
│ rag │  │ simple │
│     │  │        │
└──┬──┘  └───┬────┘
   │         │
   └────┬────┘
        ▼
  ┌──────────┐
  │ call_llm │ ← Structured output (response + tool + args)
  └────┬─────┘
       │
  ┌────┴────┐
  │ router  │
  └──┬───┬──┘
     │   │
     ▼   ▼
┌────────┐ END
│call_tool│
│(remember)│
└────┬────┘
     │
     ▼
    END
```

### State Shape

```python
class AgentState(TypedDict):
    messages: list[BaseMessage]
    memory: dict          # {"weight": "80kg", "height": "183cm", "goal": "lose fat"}
    tool: str             # "remember" or "none"
    args: List[str]       # ["weight", "80kg"]
```

---

## Project Structure

```
sports_agent/
├── main.py              # Flask API + session management
├── nodes.py             # LangGraph nodes, RAG, classifier, routing
├── state.py             # AgentState TypedDict
├── structured.py        # Pydantic response schema
├── DiSports.txt         # Knowledge base — fitness, nutrition, training
├── index.html           # Web UI with live stats bar
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Knowledge Base (`DiSports.txt`)

The RAG source covers:
- **Exercise splits**: Push/Pull/Legs, Upper/Lower, Full-Body, Body Part splits — with target muscles and use-case recommendations
- **Nutrition plans**: Bulking (caloric surplus, high protein), Cutting (deficit, lean meats), Maintenance (balanced macros)
- **Training types**: Cardio (HIIT, steady-state), Strength (weights, bodyweight, bands), Endurance (running, swimming, cycling), Mobility (yoga, stretching, pilates)
- **Health tips**: Hydration, sleep, stress management, progressive overload
- **Personalization**: Adjust plans based on user's weight, height, and goals

---

## Setup

```bash
cd sports_agent

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Fill in your Groq and Cohere API keys
```

### Required API Keys
- **Groq** — for LLM inference
- **Cohere** — for embeddings used in FAISS similarity search

### Running

```bash
python main.py
# Open http://localhost:5000
```

The web UI has a chat interface with a live stats panel showing stored user data (weight, height, goals) as it gets collected during the conversation.

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `api_key` | Groq API key |
| `COHERE_API_KEY` | Cohere API key for embeddings |
| `LLM_BASE_URL` | LLM endpoint (default: `https://api.groq.com/openai/v1`) |
| `LLM_MODEL` | Model name (default: `openai/gpt-oss-120b`) |

---

## Tech Stack

| Layer | Tech |
|-------|------|
| Orchestration | LangGraph (StateGraph, conditional edges) |
| LLM | GPT-OSS 120B via Groq |
| Embeddings | Cohere embed-english-v3.0 |
| Vector Store | FAISS |
| Structured Output | Pydantic + `with_structured_output()` |
| API | Flask + Flask-CORS |
| Frontend | Vanilla HTML/CSS/JS |

---

## What I Implemented

- LLM-as-router pattern — using a language model as a classifier to conditionally branch the graph before the main inference call
- Dynamic system prompts that update with user profile data as it gets collected through tool calls
- RAG retrieval selective by message type (only fitness queries touch the vector store)
- Session-based state management in Flask for multi-user support
- Full web UI with live data display — the stats bar updates as the agent learns about the user
