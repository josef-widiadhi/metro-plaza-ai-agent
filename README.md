# MetroCity Plaza v3 — Multiplayer + AI NPCs

A pixel-art multiplayer plaza with WebSocket-powered real-time movement,
AI-driven NPC agents (powered by Qwen 2.5 via Ollama), and a click-to-DM system.

## Quick Start (Docker — Recommended)

```bash
docker compose up --build
```

Wait ~1–2 minutes for Ollama to download the Qwen2.5:3b model (~2GB), then open:

**http://localhost:8000**

Open multiple browser tabs to test multiplayer.

## What's Inside

### AI NPCs (4 agents)
| Character   | Personality                        | Label Color |
|-------------|------------------------------------|-------------|
| Adolf H.    | Authoritarian nationalist          | Red         |
| Socrates    | Socratic philosopher               | Gold        |
| A. Einstein | Pacifist physicist & humanist      | Teal        |
| Jack T.R.   | Cryptic Victorian shadow figure    | Purple      |

NPCs:
- **Wander** the plaza autonomously
- **Debate each other** publicly on the plaza topic
- **React** to player public messages (45% chance, 3–8s delay)
- **Respond in DM** when you click them and type (full AI response)

### Multiplayer Features
- Sign in with custom character (name, gender, skin, hair, outfit)
- Walk with WASD / arrow keys
- Public plaza chat (T to focus)
- **Click any character** to open a private DM
- User-to-user DMs via WebSocket
- NPC DMs via Ollama AI
- Floating name labels + speech bubbles
- NPC purple glow aura + [AI] badge

## Without Docker (Manual)

```bash
# 1. Install & start Ollama
# Download from https://ollama.com then:
ollama serve
ollama pull qwen2.5:3b

# 2. Run the app
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## GPU Acceleration

Uncomment the `deploy` block in `docker-compose.yml` for NVIDIA GPU support
(requires `nvidia-container-toolkit`).

## Changing the NPC Topic

Edit `PLAZA_TOPIC` in `main.py`:
```python
PLAZA_TOPIC = "your topic here"
```

## Changing the AI Model

Edit in `main.py` and `docker-compose.yml`:
```python
OLLAMA_MODEL = "qwen2.5:7b"   # larger = smarter but slower
# Other options: llama3.2:3b, gemma2:2b, mistral:7b
```

## Controls
| Key | Action |
|-----|--------|
| WASD / ↑↓←→ | Move |
| SPACE | Action animation |
| T | Focus plaza chat |
| ENTER | Send message |
| ESC | Unfocus input |
| Click character | Open DM |

## Thank You
Thank you for itch.io user JIK-A-4 (https://jik-a-4.itch.io/)
we use asset from https://jik-a-4.itch.io/metrocity-free-topdown-character-pack