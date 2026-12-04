"""'What did I miss?' agent for a class WhatsApp group.

Given an exported WhatsApp chat and a question of the form "I was offline from X to Y, what did I
miss?", it returns the quizzes, exams, labs, vivas and assignment deadlines that were announced or
changed while the student was away and are still coming up.

This is the version your team starts from. It works, but it was written in a hurry.
"""

import re
from datetime import datetime, timedelta

from harness.llm import chat

# ---- EDIT: settings in one place (no magic numbers inside the code) ----
MAX_OUTPUT_TOKENS = 160
REPLY_WINDOW = 3          # an answer within 3 messages of a question is kept
CHATTER_REPEATS = 3       # text seen 3+ times with no real date is chatter
DAYS_IN_WEEK = 7
MONTH_PREFIX = 3
COURSES = ["DSA", "OS", "CN", "DBMS", "PROB"]
KINDS = ["quiz", "exam", "assignment", "lab", "viva"]
EVENT_WORDS = ["quiz", "exam", "assignment", "lab", "viva", "project", "phase", "paper", "mid-sem",
               "midsem", "endsem", "end-term", "eval", "deadline", "due", "submission", "test"]
CHANGE_WORDS = ["moved", "postpone", "prepone", "extend", "cancel", "reschedul", "changed",
                "correction", "shifted"]
ANSWER_WORDS = ["haan", "han", "yes", "no", "nahi"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
RELATIVE = {"kal": 1, "tomorrow": 1, "tmrw": 1, "parso": 2, "today": 0, "aaj": 0}

LINE = re.compile(r"(?P<date>\d\d/\d\d/\d\d), (?P<time>\d{1,2}:\d\d [ap]m) - (?P<rest>.*)")
SENDER = re.compile(r"(?P<sender>[^:]{1,40}): (?P<text>.*)")
MON = "(?P<mon>" + "|".join(MONTHS) + r")[a-z]*"
WD = "(?P<wd>" + "|".join(WEEKDAYS) + ")"
DAY_MONTH = re.compile(r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+" + MON + r"\b", re.I)
ORDINAL = re.compile(r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)\b(?!\s+" + MON + ")", re.I)
WEEKDAY = re.compile(r"\b" + WD + r"\b(?!\s*,?\s*\d)(?!\s+after\b)", re.I)
WEEKDAY_AFTER = re.compile(r"\b" + WD + r"\s+after\s+(?P<name>\w+)", re.I)
PERIOD = re.compile(r"(?P<name>\w+) is from \d{1,2}\w* to (?P<day>\d{1,2})\w*\s+" + MON, re.I)
REL = re.compile(r"\b(?P<word>" + "|".join(RELATIVE) + r")\b", re.I)
CANCELLED = re.compile(r"\b(?:is|are|got|been)\s+cancel", re.I)
REPLY_LINE = re.compile(r"(?P<id>\d+)\s*\|\s*(?P<course>\w+)\s*\|\s*(?P<kind>\w+)\s*\|\s*"
                        r"(?P<date>\d{4}-\d\d-\d\d)")

# ---- EDIT: one prompt, written once (it was pasted four times) ----
PROMPT = """\
A student muted their class WhatsApp group. These are the messages about course events, oldest \
first. BEFORE = sent before the student went offline, AWAY = sent while they were offline. Dates \
in {{braces}} are already worked out for you: use them.

{messages}

List the events the student needs, using the LATEST information in all the messages:
- include an event only if an AWAY message announced it, changed it or answered a question about it;
- apply moves, postponements, extensions and corrections, and keep only the newest date;
- leave out cancelled events, rumours that someone denied, and questions nobody answered;
- leave out events dated before {cutoff}.
Courses: DSA, OS, CN, DBMS, PROB.
Kinds: quiz; exam (mid-sem, endsem, end-term, paper); assignment (also project or phase \
deadlines); lab (lab exam, lab eval); viva.
Write one line per event: id|COURSE|kind|YYYY-MM-DD, where id is the number of the newest message \
about that event. Write NONE if there are none. Write nothing else."""


def has_word(text, words, whole=False):
    end = r"\b" if whole else ""
    return any(re.search(r"\b" + re.escape(w) + end, text, re.I) for w in words)


# ---- EDIT: parser keeps multi-line messages instead of silently dropping them ----
def read_chat(chat_path):
    with open(chat_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    msgs, system_line = [], False
    for line in lines:
        m = LINE.match(line)
        if not m:  # continuation of the previous message ("DSA quiz 2 - Thu 12 Nov")
            if msgs and not system_line and line.strip():
                msgs[-1]["text"] += " / " + line.strip()
            continue
        who = SENDER.match(m["rest"])
        system_line = who is None  # "Rohan left", "X created group"
        if who and who["text"] not in ("<Media omitted>", "This message was deleted"):
            t = datetime.strptime(m["date"] + " " + m["time"], "%d/%m/%y %I:%M %p")
            msgs.append({"id": len(msgs) + 1, "time": t, "sender": who["sender"],
                         "text": who["text"]})
    return msgs


# ---- EDIT: work out dates in Python (kal, parso, next tuesday, 13th, after Utsav) ----
def next_weekday(after, name):
    gap = (WEEKDAYS.index(name.lower()) - after.weekday()) % DAYS_IN_WEEK
    return after + timedelta(days=gap or DAYS_IN_WEEK)


def day_month(m, year):
    try:
        return datetime(year, MONTHS.index(m["mon"].lower()[:MONTH_PREFIX]) + 1, int(m["day"])).date()
    except ValueError:
        return None


def ordinal(m, sent):
    year, month = sent.year, sent.month
    if int(m["day"]) < sent.day:
        year, month = (year + 1, 1) if month == len(MONTHS) else (year, month + 1)
    try:
        return datetime(year, month, int(m["day"])).date()
    except ValueError:
        return None


def find_dates(text, sent, periods):
    found = [(m[0], day_month(m, sent.year)) for m in DAY_MONTH.finditer(text)]
    found += [(m[0], ordinal(m, sent)) for m in ORDINAL.finditer(text)]
    found += [(m[0], sent + timedelta(days=RELATIVE[m["word"].lower()])) for m in REL.finditer(text)]
    found += [(m[0], next_weekday(sent, m["wd"])) for m in WEEKDAY.finditer(text)]
    found += [(m[0], next_weekday(periods[m["name"].lower()], m["wd"]))
              for m in WEEKDAY_AFTER.finditer(text) if m["name"].lower() in periods]
    return [(phrase, d) for phrase, d in found if d]


# ---- EDIT: step 1 is plain Python now (it was one LLM call per message) ----
def is_relevant(msg, after_question, chatter):
    text = msg["text"]
    if text.lower() in chatter:
        return False
    signal = bool(msg["dates"]) or has_word(text, CHANGE_WORDS)
    if has_word(text, EVENT_WORDS) and (signal or "?" in text):
        return True
    if text.lower().startswith("forwarded"):
        return False
    return after_question and (signal or has_word(text, ANSWER_WORDS, whole=True))


def filter_messages(msgs, since, asked_on):
    periods = {}
    for msg in msgs:
        for m in PERIOD.finditer(msg["text"]):
            periods[m["name"].lower()] = day_month(m, msg["time"].year)
    counts = {}
    for msg in msgs:
        counts[msg["text"].lower()] = counts.get(msg["text"].lower(), 0) + 1
    chatter = {t for t, n in counts.items() if n >= CHATTER_REPEATS and not DAY_MONTH.search(t)}
    relevant, seen, last_question = [], set(), -REPLY_WINDOW - 1
    for i, msg in enumerate(m for m in msgs if m["time"] <= asked_on):
        msg["dates"] = find_dates(msg["text"], msg["time"].date(), periods)
        msg["away"] = msg["time"] >= since
        still_open = any(d >= since.date() for _, d in msg["dates"])
        key = (msg["away"], msg["text"])
        if key not in seen and (msg["away"] or still_open) and is_relevant(
                msg, i - last_question <= REPLY_WINDOW, chatter):
            relevant.append(msg)
            seen.add(key)
        if "?" in msg["text"] and has_word(msg["text"], EVENT_WORDS):
            last_question = i
    return relevant


# ---- EDIT: checks on the model's answer, in Python ----
def is_cancelled(event, source_id, relevant):
    for msg in relevant:
        if msg["id"] >= source_id and CANCELLED.search(msg["text"]) \
                and has_word(msg["text"], [event["course"]], whole=True) \
                and has_word(msg["text"], [event["kind"]]) \
                and (not msg["dates"] or any(str(d) == event["date"] for _, d in msg["dates"])):
            return True
    return False


def parse_reply(reply, relevant, asked_on):
    away_ids = {msg["id"] for msg in relevant if msg["away"]}
    newest = {}
    for m in REPLY_LINE.finditer(reply):
        event = {"course": m["course"].upper(), "kind": m["kind"].lower(), "date": m["date"]}
        source_id = int(m["id"])
        if event["course"] not in COURSES or event["kind"] not in KINDS \
                or source_id not in away_ids or event["date"] < asked_on.strftime("%Y-%m-%d") \
                or is_cancelled(event, source_id, relevant):
            continue
        key = (event["course"], event["kind"])
        if key not in newest or source_id > newest[key][0]:
            newest[key] = (source_id, event)
    return sorted((e for _, e in newest.values()), key=lambda e: e["date"])


def answer(question, chat_path):
    # read the chat file
    msgs = read_chat(chat_path)

    since = datetime.strptime(question["since"], "%Y-%m-%d %H:%M")
    asked_on = datetime.strptime(question["asked_on"], "%Y-%m-%d %H:%M")

    # step 1 (filter): EDIT - plain Python instead of one LLM call per message
    relevant = filter_messages(msgs, since, asked_on)
    if not any(msg["away"] for msg in relevant):
        return []

    # step 2 (extract): EDIT - removed; Python already worked out the dates in step 1
    window_text = ""
    for msg in relevant:
        hints = ", ".join(p + "=" + d.strftime("%Y-%m-%d %a") for p, d in msg["dates"])
        window_text += "#{} {} {} {}: {}{}\n".format(
            msg["id"], "AWAY" if msg["away"] else "BEFORE", msg["time"].strftime("%a %d %b %H:%M"),
            msg["sender"], msg["text"], " {" + hints + "}" if hints else "")

    # step 3 (resolve): EDIT - the only LLM call, short output, max_tokens set
    prompt = PROMPT.format(messages=window_text, cutoff=asked_on.strftime("%Y-%m-%d"))
    reply = chat([{"role": "user", "content": prompt}], max_tokens=MAX_OUTPUT_TOKENS)
    final = parse_reply(reply, relevant, asked_on)

    # step 4 (summarise): EDIT - removed; the summary was never returned

    return final
