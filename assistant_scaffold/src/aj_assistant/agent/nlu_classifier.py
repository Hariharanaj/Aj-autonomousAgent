"""
NLU Intent Classifier — Universal context-aware intent understanding.

Converts ANY natural language into a structured action with:
  - action: what to do
  - params: extracted parameters
  - description: plain English of exactly what will happen
  - requires_confirmation: whether to ask user before executing (decided by
    needs_confirmation() below, never by the model)
  - confidence: how certain the classification is

The confirmation step is how Codex, Claude Computer Use, and Devin work.
Aj never executes blindly — it always shows what it's about to do first.
"""

import json
import re
import subprocess
from typing import Optional, Dict, Any


import os
import sys

# Dynamic path for mac_control.py
_current_dir = os.path.dirname(os.path.abspath(__file__))
MCT_PATH = os.path.join(_current_dir, "..", "tools", "mac_control.py")

# ── Navigation URL maps ────────────────────────────────────────────────────────

YOUTUBE_PAGES = {
    "history":       "https://www.youtube.com/feed/history",
    "watch history": "https://www.youtube.com/feed/history",
    "subscriptions": "https://www.youtube.com/feed/subscriptions",
    "trending":      "https://www.youtube.com/feed/trending",
    "explore":       "https://www.youtube.com/feed/explore",
    "liked":         "https://www.youtube.com/playlist?list=LL",
    "liked videos":  "https://www.youtube.com/playlist?list=LL",
    "watch later":   "https://www.youtube.com/playlist?list=WL",
    "home":          "https://www.youtube.com",
    "shorts":        "https://www.youtube.com/shorts",
    "library":       "https://www.youtube.com/feed/library",
}

GMAIL_PAGES = {
    "inbox":    "https://mail.google.com/mail/u/0/#inbox",
    "sent":     "https://mail.google.com/mail/u/0/#sent",
    "drafts":   "https://mail.google.com/mail/u/0/#drafts",
    "spam":     "https://mail.google.com/mail/u/0/#spam",
    "starred":  "https://mail.google.com/mail/u/0/#starred",
    "trash":    "https://mail.google.com/mail/u/0/#trash",
    "compose":  "https://mail.google.com/mail/u/0/?view=cm",
}

GITHUB_PAGES = {
    "profile":       "https://github.com",
    "repos":         "https://github.com?tab=repositories",
    "repositories":  "https://github.com?tab=repositories",
    "starred":       "https://github.com?tab=stars",
    "trending":      "https://github.com/trending",
    "notifications": "https://github.com/notifications",
    "issues":        "https://github.com/issues",
    "pulls":         "https://github.com/pulls",
}

REDDIT_PAGES = {
    "home":    "https://www.reddit.com",
    "hot":     "https://www.reddit.com/",
    "new":     "https://www.reddit.com/new",
    "rising":  "https://www.reddit.com/rising",
    "top":     "https://www.reddit.com/top",
    "popular": "https://www.reddit.com/r/popular",
    "saved":   "https://www.reddit.com/user/me/saved",
}

TWITTER_PAGES = {
    "home":          "https://twitter.com/home",
    "notifications": "https://twitter.com/notifications",
    "messages":      "https://twitter.com/messages",
    "bookmarks":     "https://twitter.com/i/bookmarks",
    "trending":      "https://twitter.com/explore",
    "explore":       "https://twitter.com/explore",
    "profile":       "https://twitter.com/me",
}

AMAZON_PAGES = {
    "cart":      "https://www.amazon.in/gp/cart/view.html",
    "orders":    "https://www.amazon.in/gp/your-account/order-history",
    "wishlist":  "https://www.amazon.in/hz/wishlist/ls",
    "account":   "https://www.amazon.in/gp/css/homepage.html",
    "deals":     "https://www.amazon.in/deals",
}

# ── Classification prompt ──────────────────────────────────────────────────────

CLASSIFY_PROMPT = """You are a precise intent classifier for a Mac computer assistant called Aj.
Given ANY user query (any phrasing, tone, emotion, language mix), output a JSON array of valid action objects.
No explanation. No markdown. Just raw JSON array.
You must break down multi-step instructions into multiple actions in the array in the exact order they should be executed.

CRITICAL RULES (read FIRST before deciding):
1. If the user asks you to WRITE CODE, EXPLAIN CODE, WRITE A PROGRAM, or ANSWER A MATH/LOGIC QUESTION — action MUST be "none".
2. If the user asks a REAL-TIME question (weather, time, news, prices, "what is X now") — use get_datetime, get_weather, or web_search. Set "is_agentic": false.
3. google_search tool is specifically for opening Google in Chrome. For the assistant to find an answer itself, use is_agentic: true instead.
4. Only use browser/app actions when the user EXPLICITLY says "open", "go to", "navigate to", "show me in browser", "play on", etc.
5. "write a python program", "code a function" = action "none" (answer in chat)
6. "what's the weather", "what time is it", "latest news" = use dedicated tools, is_agentic: false.

Supported actions:
  get_datetime      - get the current date and time (for ANY timezone or "current time" question)
  get_weather       - get the current weather for a city or location
  web_search        - search the web for real-time news, prices, or facts
  youtube_play      - play/search/watch a video or song on YouTube
  youtube_navigate  - go to a specific page IN YouTube (history, subscriptions, trending, liked, watch later, shorts, library)
  spotify_play      - play music/song/playlist on Spotify app
  amazon_search     - search Amazon for a product to buy
  amazon_navigate   - go to a page in Amazon (cart, orders, wishlist, deals)
  maps_search       - find a location or get directions (explicitly asked)
  gmail_compose     - compose/write/send an email  
  gmail_navigate    - go to a page in Gmail (inbox, sent, drafts, starred, spam)
  github_navigate   - go to a page on GitHub (profile, repos, trending, notifications)
  reddit_navigate   - go to a page on Reddit (hot, new, top, saved)
  twitter_navigate  - go to a page on Twitter (home, notifications, bookmarks, explore)
  whatsapp_open     - open WhatsApp Web
  open_url          - open any specific URL the user gives
  open_app          - open a Mac application (Finder, Terminal, Notes, Calculator, etc.)
  navigate_url      - go to a specific section/page of ANY website
  volume_set        - set system volume to a level (0-100)
  volume_mute       - mute sound
  volume_unmute     - unmute sound
  screenshot        - take a screenshot of the screen
  dark_mode_on      - enable dark mode
  dark_mode_off     - disable dark mode
  wifi_on           - turn on Wi-Fi
  wifi_off          - turn off Wi-Fi
  notify            - send a macOS desktop notification
  speak_text        - speak/read aloud text using Mac TTS. Supports multilingual voice. If user wants speech in a specific language, YOU must translate the text into that language first and set the "language" param. Trigger words: speak, talk, read aloud, read it loud, read it out. Do NOT trigger on "say" or "tell" — those are conversational.
  mac_sleep         - put Mac to sleep
  close_chrome      - close all Chrome browser tabs
  finder_open       - open a folder in Finder
  remind_me         - set a reminder
  get_clipboard     - read the current clipboard content
  set_clipboard     - copy text to the clipboard
  type_text         - simulate typing text on the keyboard
  press_enter       - press the Enter/Return key
  press_escape      - press the Escape key
  app_list          - list all currently running macOS applications
  click_at          - click at specific x, y coordinates on the screen
  none              - coding help, writing code, explaining code, general knowledge conversation (NO tool needed)

Output format MUST BE A JSON ARRAY of objects:
[
  {
    "action": "ACTION_NAME",
    "params": {
      "query": "...",
      "page": "...",
      "url": "...",
      "app": "...",
      "level": 70,
      "to": "...",
      "subject": "...",
      "body": "...",
      "message": "...",
      "language": "english/hindi/tamil/french/etc.",
      "path": "...",
      "minutes": 0,
      "x": 0,
      "y": 0
    },
    "description": "Plain English: exactly what Aj will do",
    "requires_confirmation": true,
    "is_agentic": false,
    "confidence": "high"
  }
]

Rules:
- requires_confirmation is false for: get_datetime, get_weather, web_search, app_list, action=none
- requires_confirmation is true for everything else
- is_agentic is true only for multi-step local work that needs the agent loop
  (for example creating or fixing files); it is false for normal conversation
  and one-shot native actions.
- confidence is "high" when intent is unambiguous, "low" when unsure
- description must be specific: e.g. "Get current time in Asia/Kolkata timezone" not just "get time"
- For get_datetime: params must include "timezone" (IANA tz string, e.g. "Asia/Kolkata", "America/New_York") and "location" (human name)
- For get_weather: params must include "city" (e.g. "Chennai", "London")

Examples:
"open youtube first and play a tamil song and then open gmail on a new tab and draft a mail" →
[
  {"action":"youtube_play","params":{"query":"a tamil song"},"description":"Search YouTube for 'a tamil song' and autoplay","requires_confirmation":true,"confidence":"high"},
  {"action":"gmail_compose","params":{"to":"","subject":"Leave today","body":"I will be taking leave today because I am sick"},"description":"Open Gmail compose with a sick leave draft","requires_confirmation":true,"confidence":"high"}
]

"open youtube history" → [{"action":"youtube_navigate","params":{"page":"history"},"description":"Open your YouTube watch history at youtube.com/feed/history","requires_confirmation":true,"confidence":"high"}]

"go to my youtube subscriptions" → [{"action":"youtube_navigate","params":{"page":"subscriptions"},"description":"Open your YouTube subscriptions feed at youtube.com/feed/subscriptions","requires_confirmation":true,"confidence":"high"}]

"play kolaveri di" → [{"action":"youtube_play","params":{"query":"kolaveri di"},"description":"Search YouTube for 'kolaveri di' and autoplay the first result","requires_confirmation":true,"confidence":"high"}]

"im feeling sad play something" → [{"action":"youtube_play","params":{"query":"sad songs"},"description":"Play sad songs on YouTube","requires_confirmation":true,"confidence":"high"}]

"open spotify and play chill music" → [{"action":"spotify_play","params":{"query":"chill music"},"description":"Open Spotify and play chill music","requires_confirmation":true,"confidence":"high"}]

"crank it up" → {"action":"volume_set","params":{"level":90},"description":"Set system volume to 90%","requires_confirmation":true,"confidence":"high"}

"mute" → {"action":"volume_mute","params":{},"description":"Mute system audio","requires_confirmation":true,"confidence":"high"}

"go to my amazon cart" → {"action":"amazon_navigate","params":{"page":"cart"},"description":"Open your Amazon cart at amazon.in/gp/cart/view.html","requires_confirmation":true,"confidence":"high"}

"send an email to john@gmail.com saying I'll be late" → {"action":"gmail_compose","params":{"to":"john@gmail.com","subject":"Running Late","body":"I'll be late"},"description":"Open Gmail compose to john@gmail.com with subject 'Running Late'","requires_confirmation":true,"confidence":"high"}

"open my gmail inbox" → {"action":"gmail_navigate","params":{"page":"inbox"},"description":"Open your Gmail inbox","requires_confirmation":true,"confidence":"high"}

"snap a screenshot" → {"action":"screenshot","params":{},"description":"Take a screenshot of your current screen and open it","requires_confirmation":true,"confidence":"high"}

"switch to dark mode" → {"action":"dark_mode_on","params":{},"description":"Enable dark mode on your Mac","requires_confirmation":true,"confidence":"high"}

"sleep the mac" → {"action":"mac_sleep","params":{},"description":"Put your Mac to sleep immediately","requires_confirmation":true,"confidence":"high"}

"open notes app" → {"action":"open_app","params":{"app":"Notes"},"description":"Open the Notes application","requires_confirmation":true,"confidence":"high"}

"copy hello world to clipboard" → {"action":"set_clipboard","params":{"message":"hello world"},"description":"Copy 'hello world' to clipboard","requires_confirmation":false,"confidence":"high"}

"what apps are running" → {"action":"app_list","params":{},"description":"List all running applications","requires_confirmation":false,"confidence":"high"}

"type this is a test and press enter" →
[
  {"action":"type_text","params":{"message":"this is a test"},"description":"Type 'this is a test'","requires_confirmation":true,"confidence":"high"},
  {"action":"press_enter","params":{},"description":"Press Enter","requires_confirmation":true,"confidence":"high"}
]

"write a python program for two sum" → {"action":"none","params":{},"description":"Write a Python two sum solution in chat","requires_confirmation":false,"is_agentic":false,"confidence":"high"}

"write a function to reverse a string" → {"action":"none","params":{},"description":"Provide a code answer in chat","requires_confirmation":false,"is_agentic":false,"confidence":"high"}

"code a binary search algorithm" → {"action":"none","params":{},"description":"Write binary search code and explain it in chat","requires_confirmation":false,"is_agentic":false,"confidence":"high"}

"create a react portfolio app locally" → {"action":"none","params":{},"description":"Scaffold and build a React portfolio project on disk","requires_confirmation":true,"is_agentic":true,"confidence":"high"}

"build a python flask server and run it" → {"action":"none","params":{},"description":"Create Flask app files and run the server locally","requires_confirmation":true,"is_agentic":true,"confidence":"high"}

"install numpy and pandas" → {"action":"none","params":{},"description":"Install numpy and pandas via pip","requires_confirmation":true,"is_agentic":true,"confidence":"high"}

"fix the bug in my main.py" → {"action":"none","params":{},"description":"Read main.py, identify the bug, and fix it on disk","requires_confirmation":true,"is_agentic":true,"confidence":"high"}

"set up a new nextjs project" → {"action":"none","params":{},"description":"Scaffold a new Next.js project in the current directory","requires_confirmation":true,"is_agentic":true,"confidence":"high"}

"what's the weather today" → [{"action":"get_weather","params":{"city":"current location"},"description":"Get current weather","requires_confirmation":false,"is_agentic":false,"confidence":"high"}]

"weather in chennai" → [{"action":"get_weather","params":{"city":"Chennai"},"description":"Get current weather in Chennai","requires_confirmation":false,"is_agentic":false,"confidence":"high"}]

"current time in india" → [{"action":"get_datetime","params":{"timezone":"Asia/Kolkata","location":"India"},"description":"Get current time in India (IST)","requires_confirmation":false,"is_agentic":false,"confidence":"high"}]

"what time is it in london" → [{"action":"get_datetime","params":{"timezone":"Europe/London","location":"London"},"description":"Get current time in London (GMT/BST)","requires_confirmation":false,"is_agentic":false,"confidence":"high"}]

"what time is it" → [{"action":"get_datetime","params":{"timezone":"Asia/Kolkata","location":"India"},"description":"Get current local time","requires_confirmation":false,"is_agentic":false,"confidence":"high"}]

"tell me about machine learning" → {"action":"none","params":{},"description":"Explain machine learning in chat","requires_confirmation":false,"is_agentic":false,"confidence":"high"}

"how does quicksort work" → {"action":"none","params":{},"description":"Explain quicksort algorithm in chat","requires_confirmation":false,"confidence":"high"}

"what is bitcoin" → {"action":"none","params":{},"description":"Explain Bitcoin conversationally in chat","requires_confirmation":false,"confidence":"high"}

"what is python" → {"action":"none","params":{},"description":"Answer a knowledge question about Python","requires_confirmation":false,"confidence":"high"}

"hi how are you" → {"action":"none","params":{},"description":"Conversational greeting","requires_confirmation":false,"confidence":"high"}

"Explain AI in Tamil and read it aloud" →
[
  {"action":"speak_text","params":{"message":"செயற்கை நுண்ணறிவு என்பது கணினிகள் மனிதர்களைப் போல சிந்திக்கவும் கற்றுக்கொள்ளவும் உதவும் ஒரு தொழில்நுட்பமாகும்.","language":"tamil"},"description":"Translate AI explanation to Tamil and speak it aloud using Vani voice","requires_confirmation":true,"confidence":"high"}
]

"Speak good morning in Hindi" →
[{"action":"speak_text","params":{"message":"सुप्रभात, आपका दिन शुभ हो","language":"hindi"},"description":"Speak good morning in Hindi using Lekha voice","requires_confirmation":true,"confidence":"high"}]

"Read this out loud: I love coding" →
[{"action":"speak_text","params":{"message":"I love coding","language":"english"},"description":"Speak the given text in English","requires_confirmation":true,"confidence":"high"}]

"Tell me about machine learning" → {"action":"none","params":{},"description":"Explain machine learning in chat (no speech — 'tell' is not a speech trigger)","requires_confirmation":false,"is_agentic":false,"confidence":"high"}

"Say hello to everyone" → {"action":"none","params":{},"description":"Conversational reply (no speech — 'say' is not a speech trigger)","requires_confirmation":false,"is_agentic":false,"confidence":"high"}

"help me write a function" → {"action":"none","params":{},"description":"Coding assistance","requires_confirmation":false,"confidence":"high"}
"""

# ── Yes/No detection ───────────────────────────────────────────────────────────

YES_WORDS = {
    "yes", "sure", "yeah", "yep", "ok", "okay", "go", "go ahead", "proceed",
    "do it", "confirm", "yup", "absolutely", "haan", "ha", "please do",
    "sounds good", "correct", "right", "fine", "approved", "execute",
    "run it", "do that", "let's go", "lets go", "yes please", "of course",
}

NO_WORDS = {
    "no", "cancel", "stop", "nope", "don't", "skip", "abort", "nah",
    "nevermind", "never mind", "forget it", "don't do it", "not now",
    "no thanks", "leave it", "nahi", "mat", "ruk",
}


# Words that may accompany a yes without changing its meaning ("yes please, do it")
_YES_FILLER = {"please", "it", "that", "do", "ahead", "aj", "now", "and", "then", "thanks", "thank", "you", "i"}
_STRONG_YES = {"yes", "yeah", "yep", "yup", "sure", "confirm", "proceed", "haan"}
# Words that turn a reply into a refusal or a changed request
_NEGATIONS = {"not", "dont", "never", "wait", "cant", "wont", "shouldnt"}
_QUALIFIERS = {"but", "instead", "except", "only", "first", "or", "if", "after", "later", "change"}


def _reply_words(text: str) -> list:
    t = text.strip().lower().replace("\u2019", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", t)


def is_no(text: str) -> bool:
    words = _reply_words(text)
    if " ".join(words) in NO_WORDS or any(w in NO_WORDS for w in words):
        return True
    # Short replies such as "not ok" or "that's not right"
    return len(words) <= 6 and any(w in _NEGATIONS for w in words)


def is_yes(text: str) -> bool:
    """
    True only when the whole reply is an approval. This gates real actions, so a
    reply that also refuses, qualifies or asks something is never a yes.
    """
    words = _reply_words(text)
    if not words or "?" in text or is_no(text):
        return False
    if " ".join(words) in YES_WORDS:
        return True
    if any(w in _NEGATIONS or w in _QUALIFIERS for w in words):
        return False
    if words[0] in _STRONG_YES and len(words) <= 5:     # "yes open it"
        return True
    return (
        any(w in YES_WORDS for w in words)
        and all(w in YES_WORDS or w in _YES_FILLER for w in words)
    )


# ── mac_control.py executor ────────────────────────────────────────────────────

def _run_mct(command: str, *args: str) -> str:
    """Run mac_control.py using subprocess.run with a list of arguments for safety."""
    cmd_list = [sys.executable, MCT_PATH, command] + list(args)
    try:
        result = subprocess.run(cmd_list, capture_output=True, text=True, timeout=25)
        return result.stdout.strip() or result.stderr.strip() or "[done]"
    except Exception as e:
        return f"Error: {str(e)}"


# ── Main classification call ───────────────────────────────────────────────────

_SUPPORTED_ACTIONS = {
    "get_datetime", "get_weather", "web_search", "youtube_play",
    "youtube_navigate", "spotify_play", "amazon_search", "amazon_navigate",
    "maps_search", "gmail_compose", "gmail_navigate", "github_navigate",
    "reddit_navigate", "twitter_navigate", "whatsapp_open", "open_url",
    "open_app", "navigate_url", "volume_set", "volume_mute", "volume_unmute",
    "screenshot", "dark_mode_on", "dark_mode_off", "wifi_on", "wifi_off",
    "notify", "speak_text", "mac_sleep", "close_chrome", "finder_open",
    "remind_me", "get_clipboard", "set_clipboard", "type_text", "press_enter",
    "press_escape", "app_list", "click_at", "none",
}


# The only actions that run without the user's "yes". They look something up and
# change nothing. Reading the clipboard is not here: it often holds passwords, and
# whatever is read is saved in the conversation.
_RUNS_WITHOUT_ASKING = {"get_datetime", "get_weather", "web_search", "app_list"}


def needs_confirmation(intent: dict) -> bool:
    """
    Decide whether the user must approve an intent first. The model's own
    requires_confirmation value is ignored: a wrong answer there would let AJ act
    without asking. Anything not known to be harmless needs approval.
    """
    if intent.get("is_agentic", False):
        return True
    action = intent.get("action", "none")
    return action != "none" and action not in _RUNS_WITHOUT_ASKING


def _none_intent(description: str) -> dict:
    return {
        "action": "none", "params": {}, "description": description,
        "requires_confirmation": False, "is_agentic": False, "confidence": "high",
    }


# Only a plain question about the local clock or weather is unambiguous. Anything
# else ("time in London", "time complexity", "build a weather app") goes to the model.
_TIME_RE = re.compile(
    r"\b(?:what(?:'s| is)?|current)\s+(?:the\s+)?(?:current\s+)?time"
    r"(?:\s+is\s+it)?(?:\s+(?:right\s+)?now)?(?:\s+in\s+india)?(?:\s+please)?\W*$"
)
_WEATHER_RE = re.compile(
    r"\bweather\b|\btemperature\s+(?:in|at|outside|today|now|right now|here)\b|\btemperature\W*$"
)
_BUILD_RE = re.compile(
    r"\b(?:apps?|api|widget|code|script|website|webpage|component|function|program|dashboard|model|dataset|config)\b"
)


def _fast_intent(query: str) -> Optional[list]:
    """Handle unambiguous, low-risk intents without an extra model call."""
    q = query.strip().lower()
    if not q:
        return [_none_intent("No request provided")]
    if q in {"hi", "hello", "hey", "hey aj", "good morning", "good evening", "thanks", "thank you"}:
        return [_none_intent("Conversational reply")]

    if re.match(r"^(what|how|why|explain|tell me|help me)\b", q):
        live = ("latest", "current", "today", "now", "price", "news", "weather", "time")
        agent = ("locally", "on disk", "in my file", "in the project", "run it")
        if not any(marker in q for marker in live + agent):
            return [_none_intent("Answer the question conversationally")]

    if _WEATHER_RE.search(q) and not _BUILD_RE.search(q) and "latest news" not in q:
        match = re.search(r"\b(?:in|at|for)\s+(.+?)(?:\?|$)", query.strip(), re.IGNORECASE)
        city = match.group(1).strip() if match else ""
        city = re.sub(r"\s*\b(right now|now|today|currently)\W*$", "", city, flags=re.IGNORECASE)
        city = city.strip(" .,!") or "current location"
        return [{"action": "get_weather", "params": {"city": city},
                 "description": f"Get current weather in {city}",
                 "requires_confirmation": False, "is_agentic": False, "confidence": "high"}]

    if _TIME_RE.search(q):
        return [{"action": "get_datetime", "params": {"timezone": "Asia/Kolkata", "location": "India"},
                 "description": "Get the current local time", "requires_confirmation": False,
                 "is_agentic": False, "confidence": "high"}]
    if q in {"mute", "mute audio", "mute the volume"}:
        return [{"action": "volume_mute", "params": {}, "description": "Mute system audio", "requires_confirmation": True, "is_agentic": False, "confidence": "high"}]
    if q in {"unmute", "unmute audio", "unmute the volume"}:
        return [{"action": "volume_unmute", "params": {}, "description": "Unmute system audio", "requires_confirmation": True, "is_agentic": False, "confidence": "high"}]
    if q in {"what apps are running", "what applications are running", "list running apps"}:
        return [{"action": "app_list", "params": {}, "description": "List all running applications", "requires_confirmation": False, "is_agentic": False, "confidence": "high"}]
    if q in {"get clipboard", "read clipboard", "what is on my clipboard"}:
        return [{"action": "get_clipboard", "params": {}, "description": "Read the current clipboard", "requires_confirmation": True, "is_agentic": False, "confidence": "high"}]
    if q in {"take a screenshot", "take screenshot", "screenshot"}:
        return [{"action": "screenshot", "params": {}, "description": "Take a screenshot of the current screen", "requires_confirmation": True, "is_agentic": False, "confidence": "high"}]
    return None


def _normalize_intent(item: dict) -> dict:
    """Keep model-generated actions inside the application contract."""
    raw_action = str(item.get("action", "none")).strip()
    action = raw_action
    unknown_action = action not in _SUPPORTED_ACTIONS
    if unknown_action:
        action = "none"
    params = item.get("params") if isinstance(item.get("params"), dict) else {}
    if action == "none" or unknown_action:
        params = {}
    intent = {
        **item, "action": action, "params": params,
        "is_agentic": False if unknown_action else (bool(item.get("is_agentic", False)) if action == "none" else False),
    }
    intent["requires_confirmation"] = needs_confirmation(intent)
    return intent


def classify_intents(query: str, llm, history: Optional[list] = None) -> list:
    """
    Use the LLM to classify intent. Returns a list of parsed intent dicts.
    Returns [{"action": "none"}] on failure.
    """
    quick = _fast_intent(query)
    if quick is not None:
        return quick

    from aj_assistant.llm.base import Message

    messages = [Message(role="system", content=CLASSIFY_PROMPT)]
    
    # Inject conversational history for context if available
    if history:
        for entry in history:
            role = entry.get("role", "user")
            content = entry.get("content", "")
            if content:
                messages.append(Message(role=role, content=f"[Context/Previous Memory]: {content}"))
                
    messages.append(Message(role="user", content=query))

    try:
        response = llm.chat(messages)
        raw = response.content.strip()
    except Exception:
        return [{"action": "none", "params": {}, "requires_confirmation": False}]

    # Extract JSON array
    json_match = re.search(r'\[.*\]', raw, re.DOTALL)
    if not json_match:
        # Fallback to single object
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                return [_normalize_intent(parsed)] if isinstance(parsed, dict) else [{"action": "none", "params": {}, "requires_confirmation": False}]
            except:
                pass
        return [{"action": "none", "params": {}, "requires_confirmation": False}]

    try:
        intents = json.loads(json_match.group(0))
        if isinstance(intents, dict):
            return [_normalize_intent(intents)]
        if isinstance(intents, list) and all(isinstance(item, dict) for item in intents):
            return [_normalize_intent(item) for item in intents] or [{"action": "none", "params": {}, "requires_confirmation": False}]
        return [{"action": "none", "params": {}, "requires_confirmation": False}]
    except json.JSONDecodeError:
        return [{"action": "none", "params": {}, "requires_confirmation": False}]


# ── Action executor ────────────────────────────────────────────────────────────

def execute_action(action: str, params: dict) -> str:
    """Execute a classified action using mac_control.py. Returns output string."""

    # The model may send explicit nulls; treat them as "not provided".
    params = {k: v for k, v in (params or {}).items() if v is not None}
    q = str(params.get("query", "")).strip()
    page = str(params.get("page", "")).lower().strip()
    level = params.get("level", 70)
    message = params.get("message", "Done!")
    url = params.get("url", "")
    app = params.get("app", "")
    path = params.get("path", "")
    to = params.get("to", "")
    subject = params.get("subject", "Hello")
    body = params.get("body", "")
    minutes = params.get("minutes", 0)
    x = params.get("x", 0)
    y = params.get("y", 0)

    # ── Date / Time (pure Python clock — no LLM, no web call, instant) ─────────
    if action == "get_datetime":
        import datetime
        timezone = params.get("timezone", "Asia/Kolkata")
        location = params.get("location", "India")
        try:
            try:
                from zoneinfo import ZoneInfo
                tz = ZoneInfo(timezone)
            except ImportError:
                import pytz
                tz = pytz.timezone(timezone)
            now = datetime.datetime.now(tz)
            time_str = now.strftime("%I:%M:%S %p %Z, %A, %d %B %Y.")
            return f"The current time in {location} is **{time_str}**"
        except Exception as e:
            now = datetime.datetime.now()
            return f"Current time (local): **{now.strftime('%I:%M:%S %p, %A, %d %B %Y')}** (timezone lookup failed: {e})"

    # ── Weather (open-meteo + geocoding — free, no API key) ─────────────────
    elif action == "get_weather":
        import urllib.request, urllib.parse, json
        city = str(params.get("city", "")).strip()
        if not city or city.lower() in ("current location", "here", "my location", ""):
            city = "Chennai"
        try:
            # Step 1: geocode city to lat/lon
            geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(city)}&count=1&language=en&format=json"
            with urllib.request.urlopen(geo_url, timeout=8) as resp:
                geo = json.loads(resp.read().decode())
            if not geo.get("results"):
                return f"Could not find location: '{city}'"
            loc  = geo["results"][0]
            lat, lon = loc["latitude"], loc["longitude"]
            name = loc.get("name", city)
            country = loc.get("country", "")

            # Step 2: fetch current weather
            wx_url = (
                f"https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                f"&current=temperature_2m,apparent_temperature,relative_humidity_2m,"
                f"wind_speed_10m,weather_code"
                f"&timezone=auto"
            )
            with urllib.request.urlopen(wx_url, timeout=8) as resp:
                wx = json.loads(resp.read().decode())
            c       = wx["current"]
            temp    = c["temperature_2m"]
            feels   = c["apparent_temperature"]
            humid   = c["relative_humidity_2m"]
            wind    = c["wind_speed_10m"]
            # WMO weather code → human description
            WMO = {0:"Clear sky",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",
                   45:"Foggy",48:"Rime fog",51:"Light drizzle",53:"Drizzle",55:"Heavy drizzle",
                   61:"Light rain",63:"Rain",65:"Heavy rain",71:"Light snow",73:"Snow",
                   75:"Heavy snow",80:"Rain showers",81:"Moderate showers",82:"Heavy showers",
                   95:"Thunderstorm",99:"Thunderstorm with hail"}
            wcode = c.get("weather_code", 0)
            desc  = WMO.get(wcode, f"Code {wcode}")
            return (
                f"**Current weather in {name}, {country}:**\n"
                f"- 🌡️ Temperature: **{temp}°C** (feels like {feels}°C)\n"
                f"- ☁️ Condition: **{desc}**\n"
                f"- 💧 Humidity: {humid}%\n"
                f"- 💨 Wind: {wind} km/h"
            )
        except Exception as e:
            return f"Could not fetch weather for '{city}': {e}"

    # ── Web Search (instant factual lookup) ──────────────────────────────────
    elif action == "web_search":
        from aj_assistant.tools.web_search_tool import WebSearchTool
        search = WebSearchTool()
        try:
            return str(search.run(query=q))
        except Exception as e:
            return f"Search failed: {e}"

    # ── YouTube ──────────────────────────────────────────────────────────────
    elif action == "youtube_play":
        return _run_mct("youtube", q or "popular songs")

    elif action == "youtube_navigate":
        target_url = None
        # Try exact page name
        for key, nav_url in YOUTUBE_PAGES.items():
            if page and (key in page or page in key):
                target_url = nav_url
                break
        # Fallback: search all keys
        if not target_url:
            for key, nav_url in YOUTUBE_PAGES.items():
                if key in q.lower():
                    target_url = nav_url
                    break
        if not target_url:
            target_url = "https://www.youtube.com"
        return _run_mct("open_url", target_url)

    # ── Spotify ───────────────────────────────────────────────────────────────
    elif action == "spotify_play":
        if not q:
            return _run_mct("open_app", "Spotify")
        return _run_mct("spotify", q)

    # ── Search ────────────────────────────────────────────────────────────────
    elif action == "google_search":
        return _run_mct("google", q)

    elif action == "amazon_search":
        return _run_mct("amazon", q)

    elif action == "amazon_navigate":
        target_url = AMAZON_PAGES.get(page, "https://www.amazon.in")
        return _run_mct("open_url", target_url)

    elif action == "maps_search":
        return _run_mct("maps", q)

    # ── Gmail ─────────────────────────────────────────────────────────────────
    elif action == "gmail_compose":
        return _run_mct("gmail", to, subject, body)

    elif action == "gmail_navigate":
        target_url = GMAIL_PAGES.get(page, "https://mail.google.com")
        return _run_mct("open_url", target_url)

    # ── Social / sites ────────────────────────────────────────────────────────
    elif action == "github_navigate":
        target_url = GITHUB_PAGES.get(page, "https://github.com")
        return _run_mct("open_url", target_url)

    elif action == "reddit_navigate":
        target_url = REDDIT_PAGES.get(page, "https://www.reddit.com")
        return _run_mct("open_url", target_url)

    elif action == "twitter_navigate":
        target_url = TWITTER_PAGES.get(page, "https://twitter.com/home")
        return _run_mct("open_url", target_url)

    elif action == "whatsapp_open":
        return _run_mct("whatsapp")

    elif action == "navigate_url" or action == "open_url":
        if url:
            return _run_mct("open_url", url)
        return "[nothing to navigate to]"

    # ── Apps ──────────────────────────────────────────────────────────────────
    elif action == "open_app":
        return _run_mct("open_app", app)

    elif action == "finder_open":
        return _run_mct("finder", path or "~")

    # ── System ────────────────────────────────────────────────────────────────
    elif action == "volume_set":
        try:
            level = int(level)
        except (ValueError, TypeError):
            level = 70
        return _run_mct("volume", str(level))

    elif action == "volume_mute":
        return _run_mct("mute")

    elif action == "volume_unmute":
        return _run_mct("unmute")

    elif action == "screenshot":
        return _run_mct("screenshot")

    elif action == "dark_mode_on":
        return _run_mct("dark_mode_on")

    elif action == "dark_mode_off":
        return _run_mct("dark_mode_off")

    elif action == "wifi_on":
        return _run_mct("wifi_on")

    elif action == "wifi_off":
        return _run_mct("wifi_off")

    elif action == "notify":
        return _run_mct("notify", message, "Aj")

    elif action == "speak_text":
        lang = params.get("language")
        msg = message or q
        if lang:
            return _run_mct("speak", msg, lang)
        return _run_mct("speak", msg)

    elif action == "mac_sleep":
        return _run_mct("sleep")

    elif action == "close_chrome":
        return _run_mct("close_chrome")

    elif action == "remind_me":
        return _run_mct("remind", message or q, str(minutes))

    # ── Keyboard / Clipboard / UI ─────────────────────────────────────────────
    elif action == "get_clipboard":
        return _run_mct("get_clipboard")

    elif action == "set_clipboard":
        return _run_mct("set_clipboard", message or q)

    elif action == "type_text":
        return _run_mct("type_text", message or q)

    elif action == "press_enter":
        return _run_mct("press_enter")

    elif action == "press_escape":
        return _run_mct("press_escape")

    elif action == "click_at":
        return _run_mct("click", str(x), str(y))

    elif action == "app_list":
        return _run_mct("app_list")

    return None  # Unknown / none → fall through to GraphAgentLoop
