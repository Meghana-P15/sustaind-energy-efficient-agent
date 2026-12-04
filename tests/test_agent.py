"""Offline tests, no model calls:  python -m unittest discover tests"""

import json
import unittest
from datetime import date, datetime

import agent

MSGS = agent.read_chat("data/chat.txt")
QUESTIONS = json.load(open("data/dev_questions.json", encoding="utf-8"))


def window(q):
    return (datetime.strptime(q["since"], "%Y-%m-%d %H:%M"),
            datetime.strptime(q["asked_on"], "%Y-%m-%d %H:%M"))


class AgentTests(unittest.TestCase):
    def test_multiline_message_kept(self):
        self.assertTrue(any("DSA quiz 2 - Thu 12 Nov" in m["text"] for m in MSGS))

    def test_dates(self):
        days = lambda t, d: [x for _, x in agent.find_dates(t, d, {})]
        self.assertEqual(days("PROB assignment 2 due parso", date(2026, 11, 15)), [date(2026, 11, 17)])
        self.assertEqual(days("OS quiz 3 next tuesday", date(2026, 11, 14)), [date(2026, 11, 17)])
        self.assertEqual(days("Monday 16th", date(2026, 11, 12)), [date(2026, 11, 16)])

    def test_every_answer_reaches_the_model(self):
        for q in QUESTIONS:
            since, asked_on = window(q)
            rel = agent.filter_messages(agent.read_chat("data/chat.txt"), since, asked_on)
            away_days = {str(d) for m in rel if m["away"] for _, d in m["dates"]}
            for e in q["answer"]:
                with self.subTest(q=q["id"], e=e):
                    self.assertIn(e["date"], away_days)

    def test_cancelled_past_and_old_are_dropped(self):
        since, asked_on = window(QUESTIONS[0])
        rel = agent.filter_messages(agent.read_chat("data/chat.txt"), since, asked_on)
        reply = "108|PROB|quiz|2026-11-09\n91|CN|lab|2026-11-04\n11|DSA|assignment|2026-11-03"
        self.assertEqual(agent.parse_reply(reply, rel, asked_on), [])


if __name__ == "__main__":
    unittest.main()
