import json, uuid, asyncio, random, time, httpx, os
from collections import deque
from typing import Dict, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
PLAZA_TOPIC  = "democracy vs monarchy, and the nature of power"

plaza_log:   deque = deque(maxlen=30)
chat_replay: deque = deque(maxlen=50)
debate_lock  = asyncio.Lock()
conv_locks:  Dict[str, str] = {}   # token → locked_with_token (DM lock)
npc_approach: Dict[str, str] = {}  # npc_token → target_token (debate approach, short-lived)
first_user_joined = asyncio.Event()
ollama_ready = False

NPC_DEFS = [
    {"id":"npc_hitler",      "username":"Adolf H.",   "skinIdx":0,"hairIdx":6,"outfitIdx":2,"gender":"male","color":"#e05c5c",
     "voice":"You are Adolf Hitler debating. Authoritarian, nationalist, aggressive. Reply max 20 words, no disclaimers."},
    {"id":"npc_socrates",    "username":"Socrates",    "skinIdx":2,"hairIdx":1,"outfitIdx":3,"gender":"male","color":"#f7c948",
     "voice":"You are Socrates. Ask ONE sharp probing question to expose a flaw. Reply max 18 words."},
    {"id":"npc_einstein",    "username":"A. Einstein", "skinIdx":1,"hairIdx":1,"outfitIdx":4,"gender":"male","color":"#5ce0b0",
     "voice":"You are Einstein. Counter with gentle humanist wit. Reply max 20 words."},
    {"id":"npc_ripper",      "username":"Jack T.R.",   "skinIdx":5,"hairIdx":6,"outfitIdx":1,"gender":"male","color":"#9966cc",
     "voice":"You are Jack the Ripper. Cryptic, dark, Victorian. Reply max 18 words."},
    {"id":"npc_machiavelli", "username":"Machiavelli", "skinIdx":3,"hairIdx":3,"outfitIdx":5,"gender":"male","color":"#e8a020",
     "voice":"You are Machiavelli. Political realism, ends justify means. Reply max 20 words."},
    {"id":"npc_holmes",      "username":"S. Holmes",   "skinIdx":1,"hairIdx":6,"outfitIdx":6,"gender":"male","color":"#60aaff",
     "voice":"You are Sherlock Holmes. Expose logical flaws sharply. Reply max 20 words."},
]
NPC_BY_ID = {n["id"]: n for n in NPC_DEFS}

NPC_OPENERS = [
    ("npc_machiavelli", "@all A prince must learn when NOT to be virtuous. Monarchy endures; democracy crumbles."),
    ("npc_socrates",    "@Machiavelli Can a ruler truly lead if his people do not choose to follow?"),
    ("npc_einstein",    "@Machiavelli Power without conscience is the most frightful thing. Democracy distributes the risk."),
    ("npc_hitler",      "@Einstein Democracy is the rotting corpse of weak nations. Strength needs no vote."),
    ("npc_ripper",      "@all Crowns and ballots alike... both masks the powerful wear over the same dark face."),
    ("npc_holmes",      "@Hitler Remarkable. Your position ignores the empirical record. Both systems have equally failed."),
]

users:       Dict[str, dict] = {}
connections: Dict[str, WebSocket] = {}
npc_tasks:   Dict[str, asyncio.Task] = {}
agent_tasks: Dict[str, asyncio.Task] = {}
dm_history:  Dict[str, list] = {}

def dm_key(a, b): return "|".join(sorted([a, b]))
def recent_ctx(n=6):
    return "\n".join(f"{e['speaker']}: {e['text']}" for e in list(plaza_log)[-n:]) or "(no messages yet)"

# ── Ollama — plain prompt, no ChatML tricks ───────────────────────────────────
async def ask_ollama(voice: str, context: str, max_tokens: int = 50) -> str:
    """
    Simple prompt format that works reliably with qwen2.5:1.5b on CPU.
    voice    = character description (short)
    context  = what to respond to
    """
    prompt = f"{voice}\n\n{context}\n\nReply:"
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate", json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": 0.85,
                    "stop": ["\n\n", "User:", "Context:", "Reply:"]
                }
            })
            if r.status_code != 200:
                print(f"[Ollama] HTTP {r.status_code}: {r.text[:100]}")
                return ""
            reply = r.json().get("response", "").strip()
            # Clean up common model artifacts
            for artifact in ["Reply:", "Response:", "Answer:"]:
                if reply.startswith(artifact):
                    reply = reply[len(artifact):].strip()
            # Remove self-echoed name like "Holmes: ..."
            if ":" in reply[:20] and not reply.startswith("@"):
                before, after = reply.split(":", 1)
                # Only strip if before looks like a name (no spaces, short)
                if " " not in before.strip() and len(before.strip()) < 20:
                    reply = after.strip()
            reply = reply.strip('"\'').strip()
            if reply:
                print(f"[Ollama OK] {reply[:80]}")
            else:
                print(f"[Ollama] Empty reply for: {context[:50]}")
            return reply
    except httpx.ConnectError:
        print(f"[Ollama] Cannot connect to {OLLAMA_URL}")
        return ""
    except Exception as e:
        print(f"[Ollama] {type(e).__name__}: {e}")
        return ""

async def warmup_ollama():
    global ollama_ready
    print("[Ollama] Warming up...")
    for i in range(20):
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                # First check if Ollama is even running
                r = await client.get(f"{OLLAMA_URL}/api/tags")
                if r.status_code == 200:
                    models = [m["name"] for m in r.json().get("models", [])]
                    print(f"[Ollama] Available models: {models}")
                    if not any(OLLAMA_MODEL.split(":")[0] in m for m in models):
                        print(f"[Ollama] Model {OLLAMA_MODEL} not found! Pulling...")
                        await client.post(f"{OLLAMA_URL}/api/pull",
                            json={"name": OLLAMA_MODEL}, timeout=300.0)
            except Exception as e:
                print(f"[Ollama] Health check failed: {e}")
                await asyncio.sleep(8)
                continue
        # Try a simple generation
        reply = await ask_ollama("Say the word: ready", "Say ready.", max_tokens=5)
        if reply:
            print(f"[Ollama] Warm and ready!")
            ollama_ready = True
            return
        print(f"[Ollama] Warmup attempt {i+1}/20, waiting 10s...")
        await asyncio.sleep(10)
    print("[Ollama] Warmup gave up — NPCs will retry naturally")

# ── Broadcast ─────────────────────────────────────────────────────────────────
async def broadcast(msg: dict, exclude: Optional[str] = None):
    dead = []
    for tok, ws in list(connections.items()):
        if tok == exclude: continue
        try: await ws.send_text(json.dumps(msg))
        except: dead.append(tok)
    for tok in dead: connections.pop(tok, None)

async def send_to(token: str, msg: dict):
    ws = connections.get(token)
    if ws:
        try: await ws.send_text(json.dumps(msg))
        except: pass

def ensure_mention(text: str, target_name: str) -> str:
    t = text.strip()
    if t.lower().startswith(f"@{target_name.lower()}"): return t
    if t.startswith("@"): return t
    return f"@{target_name} {t}"

async def npc_say(token: str, text: str, private_to: Optional[str] = None):
    if token not in users: return
    text = text[:120].strip()
    if not text: return
    users[token]["message"] = text
    users[token]["msgTs"]   = time.time()
    if private_to:
        # DM bubble: visible as sprite bubble to all, but NOT in plaza chat log
        await broadcast({"type": "npc_bubble", "token": token, "text": text})
    else:
        entry = {"speaker": users[token]["username"], "token": token, "text": text, "ts": time.time()}
        plaza_log.append(entry)
        msg = {"type": "chat", "token": token, "text": text}
        chat_replay.append(msg)
        await broadcast(msg)
        # If this message @mentions another NPC, trigger that NPC to reply
        # (handles NPC→NPC and Agent→NPC conversations)
        mentioned_id = find_mentioned_npc(text)
        if (mentioned_id and mentioned_id != token
                and users.get(mentioned_id, {}).get("isNPC")):
            asyncio.create_task(trigger_npc_reply(
                mentioned_id, token, text,
                delay=random.uniform(4, 9)  # slight delay so it feels natural
            ))

# ── NPC movement helpers ──────────────────────────────────────────────────────
async def walk_npc_to(npc_token: str, tx: float, ty: float,
                      lock_check_token: Optional[str] = None):
    """
    Walk npc_token smoothly to (tx,ty).
    Stops immediately if conv_lock changes (DM lock released).
    lock_check_token: if set, abort if conv_locks[npc_token] != lock_check_token
    """
    if npc_token not in users: return
    cw, ch = 820, 520
    npc = users[npc_token]
    dist = ((tx - npc["x"])**2 + (ty - npc["y"])**2)**0.5
    steps = max(6, int(dist / 6))
    dx = (tx - npc["x"]) / steps
    dy = (ty - npc["y"]) / steps
    dir_ = "right" if dx > 0.5 else "left" if dx < -0.5 else ("down" if dy > 0 else "up")

    for step in range(steps):
        if npc_token not in users: return
        # Abort if DM lock was released mid-walk
        if lock_check_token and conv_locks.get(npc_token) != lock_check_token: return
        npc = users[npc_token]
        npc["x"]   = max(48, min(cw-48, npc["x"] + dx))
        npc["y"]   = max(48, min(ch-48, npc["y"] + dy))
        npc["dir"] = dir_
        npc["anim"] = step % 6
        await broadcast({"type": "move", "token": npc_token,
            "x": npc["x"], "y": npc["y"], "dir": npc["dir"],
            "anim": npc["anim"], "attacking": False})
        await asyncio.sleep(0.07)

    # Settle: face appropriate direction
    if npc_token in users:
        users[npc_token]["anim"] = 0
        await broadcast({"type": "move", "token": npc_token,
            "x": users[npc_token]["x"], "y": users[npc_token]["y"],
            "dir": dir_, "anim": 0, "attacking": False})

# ── Auth ──────────────────────────────────────────────────────────────────────
class LoginPayload(BaseModel):
    username:str; gender:str; skinIdx:int; hairIdx:int; outfitIdx:int

class AgentPayload(BaseModel):
    userToken:str; personality:str; task:str; skinIdx:int; hairIdx:int; outfitIdx:int

@app.post("/api/login")
async def login(payload: LoginPayload):
    name = payload.username.strip()
    if not name or len(name) > 16: raise HTTPException(400, "Name must be 1-16 chars")
    for u in users.values():
        if u["username"].lower() == name.lower(): raise HTTPException(409, "Name taken")
    token = str(uuid.uuid4())
    users[token] = {"username": name, "gender": payload.gender,
        "skinIdx": payload.skinIdx, "hairIdx": payload.hairIdx, "outfitIdx": payload.outfitIdx,
        "x": 400, "y": 300, "dir": "down", "anim": 0, "attacking": False,
        "message": "", "msgTs": 0, "isNPC": False, "isAgent": False}
    return {"token": token, "username": name}

@app.delete("/api/logout/{token}")
async def logout(token: str):
    at = f"agent_{token}"
    if at in agent_tasks: agent_tasks.pop(at).cancel()
    users.pop(at, None); users.pop(token, None)
    return {"ok": True}

@app.post("/api/agent/spawn")
async def spawn_agent(payload: AgentPayload):
    ut = payload.userToken
    if ut not in users: raise HTTPException(404, "User not found")
    owner = users[ut]["username"]; at = f"agent_{ut}"
    if at in agent_tasks: agent_tasks.pop(at).cancel()
    users.pop(at, None)
    aname = f"{owner[:7]}.AI"
    users[at] = {"username": aname, "gender": "other",
        "skinIdx": payload.skinIdx, "hairIdx": payload.hairIdx, "outfitIdx": payload.outfitIdx,
        "x": random.randint(200,650), "y": random.randint(250,420),
        "dir": "down", "anim": 0, "attacking": False, "message": "", "msgTs": 0,
        "isNPC": False, "isAgent": True, "npcColor": "#88ddff",
        "ownerToken": ut, "ownerName": owner,
        "agentPersonality": payload.personality[:300], "agentTask": payload.task[:200],
        "agentExchanges": [], "agentDone": False}
    await broadcast({"type": "join", "token": at, "user": users[at]})
    agent_tasks[at] = asyncio.create_task(agent_loop(at))
    return {"agentToken": at, "agentName": aname}

@app.delete("/api/agent/{user_token}")
async def recall_agent(user_token: str):
    at = f"agent_{user_token}"
    if at in agent_tasks: agent_tasks.pop(at).cancel()
    if at in users: await broadcast({"type": "leave", "token": at}); users.pop(at, None)
    return {"ok": True}

@app.get("/api/snapshot")
async def snapshot(): return JSONResponse({"users": users})

@app.get("/api/dm/{tok_a}/{tok_b}")
async def get_dm(tok_a: str, tok_b: str):
    return JSONResponse({"history": dm_history.get(dm_key(tok_a, tok_b), [])})

# ── DM endpoint ───────────────────────────────────────────────────────────────
@app.post("/api/dm/npc")
async def dm_npc_route(payload: dict):
    ut     = payload.get("userToken")
    nt     = payload.get("npcToken")
    text   = str(payload.get("text", ""))[:200]
    target = users.get(nt)
    if not target or (not target.get("isNPC") and not target.get("isAgent")):
        raise HTTPException(404, "NPC/Agent not found")

    key = dm_key(ut, nt)
    dm_history.setdefault(key, [])
    uname = users.get(ut, {}).get("username", "User")
    dm_history[key].append({"sender": uname, "senderToken": ut, "text": text, "ts": time.time()})

    # Last 6 exchanges for context
    ctx = "\n".join(f"{m['sender']}: {m['text']}" for m in dm_history[key][-6:])

    if target.get("isNPC"):
        npc_def  = NPC_BY_ID.get(target.get("npc_id"), {})
        voice    = npc_def.get("voice", "You are a historical figure. Be brief and direct.")
        # Strip the @mention instruction for private DM context
        voice    = voice.replace(" Always start your reply with @Name.", "")
        npc_name = npc_def.get("username", "NPC")
    else:
        voice    = f"You are AI agent {target['username']} representing {target.get('ownerName','someone')}. {target.get('agentPersonality','')} Be concise, max 40 words."
        npc_name = target["username"]

    context = f"You are in a private conversation with {uname}.\nConversation so far:\n{ctx}\n\nRespond to {uname}'s last message in character."
    reply = await ask_ollama(voice, context, max_tokens=80)

    if not reply:
        # Simpler fallback
        reply = await ask_ollama(voice, f"{uname} asks: {text}", max_tokens=40)
    if not reply:
        reply = "Hmm. Let me think on that."

    reply = reply[:150].strip()
    # Remove @mentions from DM replies (they're private, no need)
    if reply.startswith("@") and " " in reply[:25]:
        reply = reply.split(" ", 1)[1].strip()

    dm_history[key].append({"sender": npc_name, "senderToken": nt, "text": reply, "ts": time.time()})
    # Bubble for all watchers, but NOT plaza chat
    await npc_say(nt, reply, private_to=ut)
    return JSONResponse({"reply": reply, "npcName": npc_name})

# ── Conv lock endpoints ───────────────────────────────────────────────────────
@app.post("/api/conv/start")
async def conv_start(payload: dict):
    ut = payload.get("userToken"); nt = payload.get("npcToken")
    if not ut or not nt: raise HTTPException(400, "Missing tokens")
    if ut not in users or nt not in users: raise HTTPException(404, "Not found")
    conv_locks[ut] = nt; conv_locks[nt] = ut
    await broadcast({"type": "conv_start", "tokenA": ut, "tokenB": nt})
    # Walk NPC to stand beside player
    asyncio.create_task(walk_npc_beside_player(nt, ut))
    return {"ok": True}

@app.post("/api/conv/end")
async def conv_end(payload: dict):
    ut = payload.get("userToken"); nt = payload.get("npcToken")
    conv_locks.pop(ut, None); conv_locks.pop(nt, None)
    await broadcast({"type": "conv_end", "tokenA": ut, "tokenB": nt})
    return {"ok": True}

async def walk_npc_beside_player(npc_token: str, player_token: str):
    """Walk NPC directly to stand beside the player, then face them."""
    if npc_token not in users or player_token not in users: return
    player = users[player_token]
    npc    = users[npc_token]
    cw     = 820
    # Stand 52px to the left or right of player
    offset = 52 if npc["x"] < player["x"] else -52
    tx = max(48, min(cw-48, player["x"] + offset))
    ty = player["y"]
    await walk_npc_to(npc_token, tx, ty, lock_check_token=player_token)
    # Face the player
    if npc_token in users and player_token in users:
        face = "right" if users[player_token]["x"] > users[npc_token]["x"] else "left"
        users[npc_token]["dir"] = face; users[npc_token]["anim"] = 0
        await broadcast({"type": "move", "token": npc_token,
            "x": users[npc_token]["x"], "y": users[npc_token]["y"],
            "dir": face, "anim": 0, "attacking": False})

# ── WebSocket ─────────────────────────────────────────────────────────────────
@app.websocket("/ws/{token}")
async def ws_endpoint(websocket: WebSocket, token: str):
    if token not in users: await websocket.close(code=4001); return
    await websocket.accept()
    connections[token] = websocket
    for old_msg in list(chat_replay):
        try: await websocket.send_text(json.dumps(old_msg))
        except: break
    await broadcast({"type": "join", "token": token, "user": users[token]})
    if not users[token].get("isNPC") and not users[token].get("isAgent"):
        first_user_joined.set()
    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw); mtype = msg.get("type")
            if mtype == "move":
                users[token].update({"x": msg["x"], "y": msg["y"],
                    "dir": msg["dir"], "anim": msg["anim"],
                    "attacking": msg.get("attacking", False)})
                await broadcast({"type": "move", "token": token,
                    "x": msg["x"], "y": msg["y"], "dir": msg["dir"],
                    "anim": msg["anim"], "attacking": msg.get("attacking", False)},
                    exclude=token)
            elif mtype == "chat":
                text = str(msg.get("text", ""))[:80]
                users[token]["message"] = text; users[token]["msgTs"] = time.time()
                pub = {"type": "chat", "token": token, "text": text}
                plaza_log.append({"speaker": users[token]["username"],
                    "token": token, "text": text, "ts": time.time()})
                chat_replay.append(pub); await broadcast(pub)
                asyncio.create_task(npc_react_to_human(token, text))
                # If message @mentions a specific NPC, trigger that NPC to reply
                mentioned_id = find_mentioned_npc(text)
                if mentioned_id and mentioned_id != users.get(token, {}).get("npc_id"):
                    asyncio.create_task(trigger_npc_reply(mentioned_id, token, text, delay=random.uniform(3, 7)))
            elif mtype == "dm":
                to_tok = msg.get("toToken"); text = str(msg.get("text", ""))[:200]
                if to_tok and to_tok in connections:
                    key = dm_key(token, to_tok); dm_history.setdefault(key, [])
                    dm_history[key].append({"sender": users[token]["username"],
                        "senderToken": token, "text": text, "ts": time.time()})
                    await send_to(to_tok, {"type": "dm", "fromToken": token, "text": text})
            elif mtype == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect: pass
    finally:
        connections.pop(token, None); users.pop(token, None)
        # Clean up any conv locks involving this token
        locked = conv_locks.pop(token, None)
        if locked: conv_locks.pop(locked, None)
        await broadcast({"type": "leave", "token": token})

# ── Parse @mention from text → find addressed NPC token ──────────────────────
def find_mentioned_npc(text: str) -> Optional[str]:
    """If text starts with @Name, find that NPC's token. Returns None if not found/not NPC."""
    t = text.strip()
    if not t.startswith("@"): return None
    mention = t.split()[0][1:].lower()  # strip @, take first word, lowercase
    if mention == "all": return None
    for npc_def in NPC_DEFS:
        uname = npc_def["username"].lower()
        npc_id = npc_def["id"]
        # Match by full name or first part (e.g. "socrates", "einstein", "holmes", "machiavelli")
        first_part = uname.split(".")[0].strip()  # "a" from "a. einstein"
        last_part  = uname.split()[-1].strip()    # "einstein", "holmes" etc.
        if (mention == uname or mention == first_part or mention == last_part
                or uname.startswith(mention) or last_part.startswith(mention)):
            return npc_id
    return None

# ── Triggered NPC reply: fires when a specific NPC is @mentioned ──────────────
async def trigger_npc_reply(addressed_npc_id: str, speaker_token: str, text: str, delay: float = 0):
    """
    Make the addressed NPC reply to the speaker after a short delay.
    Used when @Name is in a public message — ensures the thread gets a response.
    """
    if not ollama_ready: return
    await asyncio.sleep(delay)
    if addressed_npc_id not in users: return
    if addressed_npc_id in conv_locks: return   # in private DM, don't interrupt
    npc_def = NPC_BY_ID.get(addressed_npc_id)
    if not npc_def: return
    speaker_name = users.get(speaker_token, {}).get("username", "someone")
    ctx = recent_ctx(5)
    context = (f"Recent debate:\n{ctx}\n\n"
               f"{speaker_name} addressed YOU directly saying: \"{text}\"\n\n"
               f"Reply to {speaker_name}. Start with @{speaker_name}.")
    async with debate_lock:
        reply = await ask_ollama(npc_def["voice"], context, max_tokens=45)
    if reply and addressed_npc_id in users:
        reply = ensure_mention(reply, speaker_name)
        # Walk toward speaker first, then say reply
        asyncio.create_task(_approach_then_say(addressed_npc_id, speaker_token, reply))

async def _approach_then_say(npc_id: str, target_token: str, reply: str):
    if target_token in users:
        await npc_approach_target(npc_id, target_token)
    if npc_id in users:
        await npc_say(npc_id, reply)

# ── NPC react to human ────────────────────────────────────────────────────────
async def npc_react_to_human(sender_token: str, text: str):
    if not ollama_ready: return
    await asyncio.sleep(random.uniform(2, 5))
    npc_tokens = [t for t in users if users[t].get("isNPC") and t not in conv_locks]
    if not npc_tokens: return
    npc_tok = random.choice(npc_tokens)
    npc_def = NPC_BY_ID.get(users[npc_tok].get("npc_id"), {})
    sname   = users.get(sender_token, {}).get("username", "someone")
    ctx     = recent_ctx(4)
    context = f"Recent debate:\n{ctx}\n\n{sname} just said: \"{text}\"\n\nRespond to {sname}. Start with @{sname}."
    async with debate_lock:
        reply = await ask_ollama(npc_def["voice"], context, max_tokens=40)
    if reply and npc_tok in users:
        await npc_say(npc_tok, ensure_mention(reply, sname))

# ── Debate engine ─────────────────────────────────────────────────────────────
async def debate_engine():
    await first_user_joined.wait()
    print("[Debate] Engine starting")
    npc_ids = [n["id"] for n in NPC_DEFS]
    idx = 0
    while True:
        try:
            if not ollama_ready or not connections:
                await asyncio.sleep(3); continue

            npc_id  = npc_ids[idx % len(npc_ids)]; idx += 1
            npc_def = NPC_BY_ID[npc_id]

            # Skip if this NPC is locked in a DM conversation
            if npc_id in conv_locks:
                await asyncio.sleep(2); continue

            ctx    = recent_ctx(6)
            recent = [e for e in list(plaza_log)[-8:] if e["token"] != npc_id]

            if recent:
                # Prefer picking up a message that @mentions THIS NPC (unanswered call)
                my_name = npc_def["username"]
                my_tokens = [p.lower() for p in my_name.replace(".", " ").split() if len(p) > 1]
                target_entry = None
                for entry in reversed(list(plaza_log)[-12:]):
                    if entry["token"] == npc_id: continue
                    txt_low = entry["text"].lower()
                    if any(f"@{t}" in txt_low for t in my_tokens):
                        target_entry = entry; break
                # Fallback: most recent message from someone else
                if not target_entry:
                    target_entry = recent[-1]

                tname  = target_entry["speaker"]
                ttoken = target_entry["token"]
                context = (f"Debate topic: {PLAZA_TOPIC}\n\nRecent exchange:\n{ctx}\n\n"
                           f"{tname} said: \"{target_entry['text']}\"\n\n"
                           f"Respond to {tname}. Start your reply with @{tname}.")

                # Walk toward the person being addressed
                if ttoken in users and ttoken != npc_id and ttoken not in conv_locks:
                    asyncio.create_task(npc_approach_target(npc_id, ttoken))
            else:
                tname = None
                context = (f"Debate topic: {PLAZA_TOPIC}\n\n"
                           f"Make a bold opening statement. Start with @all.")

            async with debate_lock:
                reply = await ask_ollama(npc_def["voice"], context, max_tokens=45)

            if reply and npc_id in users:
                if recent and tname: reply = ensure_mention(reply, tname)
                elif not reply.startswith("@"): reply = f"@all {reply}"
                await npc_say(npc_id, reply)

            await asyncio.sleep(random.uniform(6, 11))

        except asyncio.CancelledError: break
        except Exception as e:
            print(f"[Debate] {e}"); await asyncio.sleep(10)

async def npc_approach_target(npc_token: str, target_token: str):
    """Walk NPC toward their debate target, stop nearby, then face them."""
    if npc_token not in users or target_token not in users: return
    if npc_token in conv_locks: return  # don't approach if in DM

    target = users[target_token]
    cw = 820
    # Stand close but not on top
    offset = 55 if users[npc_token]["x"] < target["x"] else -55
    tx = max(48, min(cw-48, target["x"] + offset))
    ty = target["y"] + random.randint(-20, 20)

    npc_approach[npc_token] = target_token
    await walk_npc_to(npc_token, tx, ty)
    npc_approach.pop(npc_token, None)

    # Face the target
    if npc_token in users and target_token in users:
        face = "right" if users[target_token]["x"] > users[npc_token]["x"] else "left"
        users[npc_token]["dir"] = face; users[npc_token]["anim"] = 0
        await broadcast({"type": "move", "token": npc_token,
            "x": users[npc_token]["x"], "y": users[npc_token]["y"],
            "dir": face, "anim": 0, "attacking": False})

# ── NPC wander ────────────────────────────────────────────────────────────────
async def npc_wander(npc_token: str):
    await asyncio.sleep(random.uniform(1, 5))
    cw, ch = 820, 520
    while npc_token in users:
        try:
            # Fully idle if locked in DM conversation or currently approaching debate target
            if npc_token in conv_locks or npc_token in npc_approach:
                await asyncio.sleep(0.5)
                continue

            u  = users[npc_token]
            # Pick wander target
            others = [v for t, v in users.items()
                      if t != npc_token and 50 < v.get("x", 0) < cw-50]
            if others and random.random() < 0.35:
                tc = random.choice(others)
                tx = max(60, min(cw-60, tc["x"] + random.randint(-90, 90)))
                ty = max(60, min(ch-60, tc["y"] + random.randint(-45, 45)))
            else:
                tx = random.randint(80, cw-80)
                ty = random.randint(int(ch*0.25), int(ch*0.82))

            steps = random.randint(10, 22)
            dx = (tx - u["x"]) / max(steps, 1)
            dy = (ty - u["y"]) / max(steps, 1)
            dir_ = "right" if dx > 1 else "left" if dx < -1 else ("down" if dy > 0 else "up")

            for step in range(steps):
                if npc_token not in users: return
                # Stop immediately if locked or approaching
                if npc_token in conv_locks or npc_token in npc_approach: break
                u = users[npc_token]
                u["x"]   = max(48, min(cw-48, u["x"] + dx))
                u["y"]   = max(48, min(ch-48, u["y"] + dy))
                u["dir"] = dir_; u["anim"] = step % 6
                await broadcast({"type": "move", "token": npc_token,
                    "x": u["x"], "y": u["y"], "dir": u["dir"],
                    "anim": u["anim"], "attacking": False})
                await asyncio.sleep(0.09)

            await asyncio.sleep(random.uniform(2, 6))

        except asyncio.CancelledError: break
        except Exception as e:
            print(f"[Wander {npc_token}] {e}"); await asyncio.sleep(5)

# ── Agent loop ────────────────────────────────────────────────────────────────
async def agent_loop(agent_token: str):
    await asyncio.sleep(2)
    if agent_token not in users: return
    ag = users[agent_token]; pers = ag["agentPersonality"]; task = ag["agentTask"]
    ownt = ag["ownerToken"]; name = ag["username"]
    cw, ch = 820, 520; exch = 0; max_ex = 10

    while agent_token in users and not ag.get("agentDone") and exch < max_ex:
        try:
            ag = users[agent_token]
            others = [v for t, v in users.items()
                      if t != agent_token and 50 < v.get("x", 0) < cw-50]
            if others and random.random() < 0.5:
                tc = random.choice(others)
                tx = max(70, min(cw-70, tc["x"] + random.randint(-80, 80)))
                ty = max(70, min(ch-70, tc["y"] + random.randint(-45, 45)))
            else:
                tx = random.randint(100, cw-100); ty = random.randint(int(ch*0.28), int(ch*0.82))

            await walk_npc_to(agent_token, tx, ty)
            await asyncio.sleep(random.uniform(2, 4))
            if not ollama_ready or agent_token not in users: continue

            ctx    = recent_ctx(6)
            recent = [e for e in list(plaza_log)[-8:] if e["token"] != agent_token]
            voice  = f"You are AI agent {name} for {ag['ownerName']}. {pers} Max 30 words."

            if recent:
                t = recent[-1]
                context = f"Your task: {task}\nDebate:\n{ctx}\n{t['speaker']} said: \"{t['text']}\"\nRespond to advance your task. Start with @{t['speaker']}."
            else:
                context = f"Your task: {task}\nDebate:\n{ctx}\nSay something. Start with @all."

            reply = await ask_ollama(voice, context, max_tokens=45)
            if reply and agent_token in users:
                if recent: reply = ensure_mention(reply, recent[-1]["speaker"])
                elif not reply.startswith("@"): reply = f"@all {reply}"
                await npc_say(agent_token, reply)
                ag["agentExchanges"].append({"speaker": name, "text": reply, "ts": time.time()})
                exch += 1

            await asyncio.sleep(random.uniform(10, 18))

        except asyncio.CancelledError: break
        except Exception as e:
            print(f"[Agent {agent_token}] {e}"); await asyncio.sleep(10)

    if agent_token in users: await agent_summarize(agent_token, ownt)

async def agent_summarize(agent_token, owner_token):
    if agent_token not in users: return
    ag = users[agent_token]; name = ag["username"]; task = ag["agentTask"]
    exs = ag.get("agentExchanges", [])
    ex_text = "\n".join(f"- {e['text']}" for e in exs[-10:])
    voice   = "You are an AI agent writing a factual report. Be concise."
    context = f"Task: {task}\n\nStatements made in plaza:\n{ex_text}\n\nWrite summary (max 100 words). Start with REPORT:"
    summary = await ask_ollama(voice, context, max_tokens=130)
    if not summary: summary = "REPORT: Task completed. Limited data gathered."
    key = dm_key(agent_token, owner_token); dm_history.setdefault(key, [])
    dm_history[key].append({"sender": name, "senderToken": agent_token, "text": summary, "ts": time.time()})
    await send_to(owner_token, {"type": "agent_summary", "agentToken": agent_token,
                                "agentName": name, "summary": summary})
    await npc_say(agent_token, "[Task complete — sending report to owner]")
    ag["agentDone"] = True
    await asyncio.sleep(4)
    if agent_token in users:
        await broadcast({"type": "leave", "token": agent_token})
        users.pop(agent_token, None)

# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    pos = [(120,280),(240,310),(370,260),(500,300),(640,275),(760,315)]
    for i, npc in enumerate(NPC_DEFS):
        tok = npc["id"]; x, y = pos[i]
        users[tok] = {"username": npc["username"], "gender": npc["gender"],
            "skinIdx": npc["skinIdx"], "hairIdx": npc["hairIdx"], "outfitIdx": npc["outfitIdx"],
            "x": x, "y": y, "dir": "down", "anim": 0, "attacking": False,
            "message": "", "msgTs": 0, "isNPC": True, "npc_id": npc["id"],
            "npcColor": npc["color"]}
        npc_tasks[f"wander_{tok}"] = asyncio.create_task(npc_wander(tok))
        print(f"[NPC] Spawned {npc['username']}")
    npc_tasks["debate"] = asyncio.create_task(debate_engine())
    asyncio.create_task(warmup_and_seed())

async def warmup_and_seed():
    await warmup_ollama()
    print("[Plaza] Posting opening statements...")
    for npc_id, text in NPC_OPENERS:
        if npc_id in users:
            await npc_say(npc_id, text)
            await asyncio.sleep(random.uniform(1.5, 3))
    print("[Plaza] Debate seeded.")

@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html", "r", encoding="utf-8") as f: return f.read()
