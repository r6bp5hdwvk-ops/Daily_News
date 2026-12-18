
#!/usr/bin/env python3
"""
Daily News Agent: multi-subscriber edition
------------------------------------------
Collects headlines from RSS feeds, picks the most important stories, and sends
the digest to everyone subscribed to your Telegram bot (plus you, via
TELEGRAM_CHAT_ID). People subscribe by opening your bot and sending /start,
and unsubscribe with /stop.

Modes:
    python news_agent.py          -> process subscribers, then send the digest
    python news_agent.py --sync   -> only process /start and /stop messages

Summarizer (first key found wins):
    ANTHROPIC_API_KEY (Claude, paid) | GEMINI_API_KEY (free tier) |
    GROQ_API_KEY (free tier) | none -> built-in no-AI mode

Subscriber privacy:
    The subscriber list is encrypted with SUBSCRIBERS_KEY before it is saved,
    so it is safe even in a public repo. Generate a key once with:
        python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    and store it as the SUBSCRIBERS_KEY secret. On GitHub Actions, the script
    refuses to store subscribers without this key.

Other environment variables:
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (you, the owner, always receive it)
    SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, EMAIL_TO (optional email to you)
    CLAUDE_MODEL, GEMINI_MODEL, GROQ_MODEL (optional model overrides)
"""

import html
import json
import os
import re
import smtplib
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

# Auto-install missing packages (handy in Google Colab)
_needed = ["feedparser", "requests"]
if os.environ.get("SUBSCRIBERS_KEY"):
    _needed.append("cryptography")
for _pkg in _needed:
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import feedparser
import requests

# Load keys from Colab Secrets if running there and not already set
try:
    from google.colab import userdata

    for _name in (
        "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY",
        "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SUBSCRIBERS_KEY",
        "SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "EMAIL_TO",
    ):
        if not os.environ.get(_name):
            try:
                os.environ[_name] = userdata.get(_name)
            except Exception:
                pass
except ImportError:
    pass

# ----------------------------------------------------------------------------
# CONFIG: edit these to suit you
# ----------------------------------------------------------------------------

FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://feeds.bbci.co.uk/news/world/asia/india/rss.xml",
    "https://www.thehindu.com/news/national/feeder/default.rss",
    "https://indianexpress.com/section/india/feed/",
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
]

INTERESTS = "India (politics, economy), world affairs, technology, business and markets"
INTEREST_KEYWORDS = [
    "india", "modi", "parliament", "rbi", "sensex", "nifty", "economy",
    "ai", "technology", "election", "court", "budget", "inflation",
]

NUM_STORIES = 7
HOURS_BACK = 24
MAX_ITEMS_PER_FEED = 25
MAX_ITEMS_TOTAL = 120

DIGEST_TIME_TEXT = "7:00 AM IST"   # shown to people when they subscribe
MAX_SUBSCRIBERS = 500              # safety cap

try:
    _BASE = Path(__file__).parent
except NameError:  # Colab / Jupyter
    _BASE = Path(".")
SEEN_FILE = _BASE / "seen.json"
STATE_ENC = _BASE / "subscribers.enc"    # encrypted (used when SUBSCRIBERS_KEY is set)
STATE_PLAIN = _BASE / "subscribers.json"  # plain text (local use only)

CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

# ----------------------------------------------------------------------------
# 1. COLLECT
# ----------------------------------------------------------------------------


def clean(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def parse_time(entry):
    t = entry.get("published_parsed") or entry.get("updated_parsed")
    if not t:
        return None
    return datetime.fromtimestamp(time.mktime(t), tz=timezone.utc)


def fetch_items():
    cutoff = datetime.now(timezone.utc) - timedelta(hours=HOURS_BACK)
    items = []
    for url in FEEDS:
        try:
            feed = feedparser.parse(url)
        except Exception as e:
            print(f"[warn] could not read {url}: {e}", file=sys.stderr)
            continue
        source = feed.feed.get("title", url)
        for entry in feed.entries[:MAX_ITEMS_PER_FEED]:
            published = parse_time(entry)
            if published and published < cutoff:
                continue
            title = clean(entry.get("title"))
            link = entry.get("link")
            if not title or not link:
                continue
            items.append(
                {"title": title, "link": link, "source": source,
                 "summary": clean(entry.get("summary"))[:300]}
            )
    return items


# ----------------------------------------------------------------------------
# 2. DEDUPLICATE + MEMORY OF SENT STORIES
# ----------------------------------------------------------------------------


def load_seen():
    if SEEN_FILE.exists():
        try:
            return set(json.loads(SEEN_FILE.read_text()))
        except Exception:
            return set()
    return set()


def save_seen(seen):
    SEEN_FILE.write_text(json.dumps(sorted(seen)[-2000:]))


def dedupe(items, seen):
    unique, links, titles = [], set(), set()
    for it in items:
        key_title = it["title"].lower()
        if it["link"] in seen or it["link"] in links or key_title in titles:
            continue
        links.add(it["link"])
        titles.add(key_title)
        unique.append(it)
    return unique[:MAX_ITEMS_TOTAL]


# ----------------------------------------------------------------------------
# 3a. SUMMARIZE WITH AN LLM (Claude / Gemini / Groq)
# ----------------------------------------------------------------------------

PROMPT = """You are a news editor writing a daily digest.

Today is {today}. Reader interests: {interests}.

Below are {n} headlines collected from RSS feeds in the last {hours} hours.
Pick the {k} most important stories. Prefer stories with real impact
over minor or sensational ones. If several headlines cover the same event,
merge them into one story.

For each story write:
- a short headline
- a 2 sentence summary based ONLY on the information given below (do not invent details)
- the source name and link

Format as plain text (no markdown symbols), numbered 1 to {k}, with a blank line
between stories. Start with one line: "Your news digest for {today}".
Finish with a one line "Why it matters today" takeaway.

HEADLINES:
{headlines}
"""


def build_prompt(items):
    headlines = "\n".join(
        f"{i + 1}. [{it['source']}] {it['title']} | {it['summary']} | {it['link']}"
        for i, it in enumerate(items)
    )
    return PROMPT.format(
        today=datetime.now().strftime("%A, %d %B %Y"),
        interests=INTERESTS,
        n=len(items),
        hours=HOURS_BACK,
        k=min(NUM_STORIES, len(items)),
        headlines=headlines,
    )


def ask_claude(prompt):
    try:
        import anthropic
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "anthropic"])
        import anthropic
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def ask_gemini(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    r = requests.post(
        url,
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=90,
    )
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


def ask_groq(prompt):
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={"model": GROQ_MODEL, "temperature": 0.3,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=90,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


# ----------------------------------------------------------------------------
# 3b. NO-AI MODE (no key needed)
# ----------------------------------------------------------------------------

STOPWORDS = set(
    "the a an and or of to in on for with at by from is are was were be as it its "
    "this that after over into new says say will has have had not but about up out "
    "than more what who how why when".split()
)


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def no_ai_digest(items):
    tokens = [words(it["title"]) for it in items]
    scored = []
    for i, it in enumerate(items):
        sources = {it["source"]}
        for j, other in enumerate(items):
            if i == j or not tokens[i] or not tokens[j]:
                continue
            overlap = len(tokens[i] & tokens[j]) / min(len(tokens[i]), len(tokens[j]))
            if overlap >= 0.5:
                sources.add(other["source"])
        text = (it["title"] + " " + it["summary"]).lower()
        hits = sum(1 for k in INTEREST_KEYWORDS if re.search(rf"\b{re.escape(k)}\b", text))
        scored.append((len(sources) * 3 + hits, it, len(sources)))
    scored.sort(key=lambda x: x[0], reverse=True)

    picked, picked_tokens = [], []
    for _, it, n_sources in scored:
        t = words(it["title"])
        if any(t and p and len(t & p) / min(len(t), len(p)) >= 0.5 for p in picked_tokens):
            continue
        picked.append((it, n_sources))
        picked_tokens.append(t)
        if len(picked) == NUM_STORIES:
            break

    lines = [f"Your news digest for {datetime.now().strftime('%A, %d %B %Y')}", ""]
    for n, (it, n_sources) in enumerate(picked, 1):
        lines.append(f"{n}. {it['title']}")
        if it["summary"]:
            lines.append(it["summary"][:220].rstrip() + ("..." if len(it["summary"]) > 220 else ""))
        extra = f" (also covered by {n_sources - 1} other source(s))" if n_sources > 1 else ""
        lines.append(f"Source: {it['source']}{extra}")
        lines.append(it["link"])
        lines.append("")
    return "\n".join(lines).strip()


def make_digest(items):
    prompt = None
    providers = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        providers.append(("Claude", ask_claude))
    if os.environ.get("GEMINI_API_KEY"):
        providers.append(("Gemini", ask_gemini))
    if os.environ.get("GROQ_API_KEY"):
        providers.append(("Groq", ask_groq))
    for name, fn in providers:
        try:
            prompt = prompt or build_prompt(items)
            print(f"Summarizing with {name}...")
            return fn(prompt)
        except Exception as e:
            print(f"[warn] {name} failed ({e}); trying next option.", file=sys.stderr)
    print("Using built-in no-AI mode (no working API key found).")
    return no_ai_digest(items)


# ----------------------------------------------------------------------------
# 4. SUBSCRIBERS (private, encrypted list)
# ----------------------------------------------------------------------------


def subscriptions_enabled():
    """On GitHub Actions the list is committed to the repo, so require encryption."""
    if os.environ.get("SUBSCRIBERS_KEY"):
        return True
    if os.environ.get("GITHUB_ACTIONS"):
        print(
            "[info] SUBSCRIBERS_KEY is not set, so subscriptions are OFF "
            "(the list would be stored unencrypted in your repo). "
            "Only the owner chat ID will receive the digest."
        )
        return False
    return True  # local/Colab use: plain file is fine


def _fernet():
    from cryptography.fernet import Fernet
    return Fernet(os.environ["SUBSCRIBERS_KEY"].encode())


def load_state():
    state = {"offset": 0, "subscribers": {}}
    if not subscriptions_enabled():
        return state
    try:
        if os.environ.get("SUBSCRIBERS_KEY"):
            if STATE_ENC.exists():
                state.update(json.loads(_fernet().decrypt(STATE_ENC.read_bytes())))
        elif STATE_PLAIN.exists():
            state.update(json.loads(STATE_PLAIN.read_text()))
    except Exception as e:
        # Never continue with an empty list: saving it would wipe all subscribers.
        sys.exit(f"Could not read the subscriber list ({e}). Check SUBSCRIBERS_KEY. Stopping.")
    return state


def save_state(state):
    if not subscriptions_enabled():
        return
    payload = json.dumps(state).encode()
    if os.environ.get("SUBSCRIBERS_KEY"):
        STATE_ENC.write_bytes(_fernet().encrypt(payload))
    else:
        STATE_PLAIN.write_bytes(payload)


# ----------------------------------------------------------------------------
# 5. TELEGRAM
# ----------------------------------------------------------------------------


def _api(method):
    return f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/{method}"


def tg_send(chat_id, text):
    """Send text to one chat. Returns 'ok', 'blocked' (user left/blocked bot) or 'error'."""
    for i in range(0, len(text), 4000):
        chunk = text[i : i + 4000]
        for attempt in range(3):
            try:
                r = requests.post(
                    _api("sendMessage"),
                    data={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True},
                    timeout=30,
                )
            except requests.RequestException as e:
                print(f"[warn] send to {chat_id} failed: {e}", file=sys.stderr)
                return "error"
            if r.status_code == 429:  # rate limited: wait and retry
                time.sleep(r.json().get("parameters", {}).get("retry_after", 2) + 1)
                continue
            if r.status_code in (400, 403):
                desc = r.text.lower()
                if r.status_code == 403 or "chat not found" in desc:
                    return "blocked"
                print(f"[warn] Telegram rejected message to {chat_id}: {r.text[:200]}", file=sys.stderr)
                return "error"
            if not r.ok:
                return "error"
            break
        time.sleep(0.05)  # stay well under Telegram's ~30 messages/second limit
    return "ok"


def sync_subscribers(state):
    """Read /start, /stop and /help messages sent to the bot since last time."""
    if not os.environ.get("TELEGRAM_BOT_TOKEN") or not subscriptions_enabled():
        return
    subs = state["subscribers"]

    while True:
        try:
            r = requests.get(
                _api("getUpdates"),
                params={"offset": state["offset"], "limit": 100, "timeout": 0,
                        "allowed_updates": json.dumps(["message"])},
                timeout=30,
            )
            r.raise_for_status()
            updates = r.json().get("result", [])
        except Exception as e:
            print(f"[warn] could not read bot messages: {e}", file=sys.stderr)
            return
        if not updates:
            return

        for upd in updates:
            state["offset"] = upd["update_id"] + 1
            msg = upd.get("message") or {}
            chat = msg.get("chat") or {}
            if chat.get("type") != "private" or "id" not in chat:
                continue
            cid = str(chat["id"])
            text = (msg.get("text") or "").strip().lower()
            cmd = text.split()[0].split("@")[0] if text else ""

            if cmd == "/start":
                if cid in subs:
                    tg_send(cid, "You're already subscribed. Send /stop to unsubscribe.")
                elif len(subs) >= MAX_SUBSCRIBERS:
                    tg_send(cid, "Sorry, this bot has reached its subscriber limit.")
                else:
                    subs[cid] = {"since": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
                    tg_send(cid, f"Subscribed! You'll get a short news digest every day at "
                                 f"{DIGEST_TIME_TEXT}. Send /stop any time to unsubscribe.")
            elif cmd == "/stop":
                if subs.pop(cid, None) is not None:
                    tg_send(cid, "Unsubscribed. Send /start if you want to come back.")
                else:
                    tg_send(cid, "You weren't subscribed. Send /start to subscribe.")
            elif cmd == "/help":
                tg_send(cid, "I send a short daily news digest.\n/start: subscribe\n/stop: unsubscribe")


def deliver(digest, state):
    """Send to all subscribers + the owner. Returns number of successful sends."""
    if not os.environ.get("TELEGRAM_BOT_TOKEN"):
        return 0
    recipients = set(state["subscribers"])
    owner = os.environ.get("TELEGRAM_CHAT_ID")
    if owner:
        recipients.add(str(owner))

    ok = 0
    for cid in sorted(recipients):
        result = tg_send(cid, digest)
        if result == "ok":
            ok += 1
        elif result == "blocked" and cid in state["subscribers"]:
            del state["subscribers"][cid]  # they blocked the bot or deleted the chat
            print(f"[info] removed inactive subscriber {cid[:3]}***")
    print(f"Delivered to {ok} of {len(recipients)} Telegram recipients.")
    return ok


def send_email(text):
    host = os.environ.get("SMTP_HOST")
    to = os.environ.get("EMAIL_TO")
    user = os.environ.get("SMTP_USER")
    password = os.environ.get("SMTP_PASSWORD")
    if not (host and to and user and password):
        return False
    msg = EmailMessage()
    msg["Subject"] = f"News digest - {datetime.now().strftime('%d %b %Y')}"
    msg["From"] = user
    msg["To"] = to
    msg.set_content(text)
    with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587"))) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)
    return True


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------


def main():
    sync_only = "--sync" in sys.argv or os.environ.get("MODE") == "sync"

    state = load_state()
    sync_subscribers(state)

    if sync_only:
        save_state(state)
        print(f"Sync done. {len(state['subscribers'])} subscriber(s).")
        return

    seen = load_seen()
    items = dedupe(fetch_items(), seen)
    if not items:
        print("No new stories found.")
        save_state(state)
        return

    print(f"Collected {len(items)} new headlines.")
    digest = make_digest(items)
    print("\n" + digest + "\n")

    sent = 0
    try:
        sent += deliver(digest, state)
    except Exception as e:
        print(f"[warn] Telegram failed: {e}", file=sys.stderr)
    try:
        if send_email(digest):
            sent += 1
    except Exception as e:
        print(f"[warn] Email failed: {e}", file=sys.stderr)

    if not sent:
        print("(Nothing was delivered. Digest printed above only.)")

    save_state(state)
    # remember stories so they aren't repeated tomorrow
    seen.update(it["link"] for it in items)
    save_seen(seen)


if __name__ == "__main__":
    main()
