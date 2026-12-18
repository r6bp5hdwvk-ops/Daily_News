#!/usr/bin/env python3
"""
Daily News Agent (works with or without an AI key)
--------------------------------------------------
Collects headlines from RSS feeds, picks the most important stories, and sends
the digest to Telegram and/or email.

Summarizer (chosen automatically, first one found wins):
    1. ANTHROPIC_API_KEY  -> Claude            (paid)
    2. GEMINI_API_KEY     -> Google Gemini     (free tier, aistudio.google.com)
    3. GROQ_API_KEY       -> Groq Llama        (free tier, console.groq.com)
    4. nothing set        -> built-in no-AI mode (ranks by how many sources
                             cover a story + your interest keywords)

Optional model overrides: CLAUDE_MODEL, GEMINI_MODEL, GROQ_MODEL

Delivery (optional, otherwise the digest is just printed):
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
    SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, EMAIL_TO

In Google Colab, add keys in the Secrets panel (key icon) and turn on
notebook access; this script reads them automatically.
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
for _pkg in ("feedparser", "requests"):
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
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "SMTP_HOST",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "EMAIL_TO",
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
# Used by the no-AI mode to boost stories you care about:
INTEREST_KEYWORDS = [
    "india", "modi", "parliament", "rbi", "sensex", "nifty", "economy",
    "ai", "technology", "election", "court", "budget", "inflation",
]

NUM_STORIES = 7
HOURS_BACK = 24
MAX_ITEMS_PER_FEED = 25
MAX_ITEMS_TOTAL = 120
try:
    SEEN_FILE = Path(__file__).with_name("seen.json")
except NameError:  # Colab / Jupyter
    SEEN_FILE = Path("seen.json")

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
                {
                    "title": title,
                    "link": link,
                    "source": source,
                    "summary": clean(entry.get("summary"))[:300],
                }
            )
    return items


# ----------------------------------------------------------------------------
# 2. DEDUPLICATE + MEMORY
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

PROMPT = """You are my personal news editor.

Today is {today}. My interests: {interests}.

Below are {n} headlines collected from RSS feeds in the last {hours} hours.
Pick the {k} most important stories for me. Prefer stories with real impact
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
        model=CLAUDE_MODEL,
        max_tokens=2000,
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
        json={
            "model": GROQ_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        },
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
    """Rank by (a) how many different sources cover the story, (b) interest keywords."""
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
        keyword_hits = sum(1 for k in INTEREST_KEYWORDS if re.search(rf"\b{re.escape(k)}\b", text))
        scored.append((len(sources) * 3 + keyword_hits, it, len(sources)))

    scored.sort(key=lambda x: x[0], reverse=True)

    picked, picked_tokens = [], []
    for _, it, n_sources in scored:
        t = words(it["title"])
        # skip near-duplicates of stories already picked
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
# 4. DELIVER
# ----------------------------------------------------------------------------


def send_telegram(text):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for i in range(0, len(text), 4000):
        r = requests.post(
            url,
            data={"chat_id": chat_id, "text": text[i : i + 4000], "disable_web_page_preview": True},
            timeout=30,
        )
        r.raise_for_status()
    return True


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
    seen = load_seen()
    items = dedupe(fetch_items(), seen)
    if not items:
        print("No new stories found.")
        return

    print(f"Collected {len(items)} new headlines.")
    digest = make_digest(items)
    print("\n" + digest + "\n")

    sent = False
    try:
        sent = send_telegram(digest) or sent
    except Exception as e:
        print(f"[warn] Telegram failed: {e}", file=sys.stderr)
    try:
        sent = send_email(digest) or sent
    except Exception as e:
        print(f"[warn] Email failed: {e}", file=sys.stderr)

    if not sent:
        print("(No delivery method configured, digest printed above only.)")

    seen.update(it["link"] for it in items)
    save_seen(seen)


if __name__ == "__main__":
    main()
