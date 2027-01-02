#!/usr/bin/env python3
"""Hold an outside pull request to CONTRIBUTING.md. Standard library only.

Reads the event GitHub wrote to GITHUB_EVENT_PATH and asks the API about the
issue and the author's other pull requests. It never runs or checks out the
pull request's code. Everything in the event is written by a stranger: it is
only ever compared, never executed.
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request

TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}
SECTIONS = ("What was wrong, and why this fixes it", "In your own words", "Proof", "AI tools used")
#: The fewest characters that can answer each section.
SHORTEST = {"AI tools used": 4}


def problems(pr, get):
    """What is missing, as sentences. `get(path)` returns the API's JSON."""
    body = re.sub(r"<!--.*?-->", "", pr.get("body") or "", flags=re.S).replace("\r", "")
    author, out = pr["user"]["login"], []

    numbers = re.findall(r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+#(\d+)", body, re.I)
    if not numbers:
        out.append("It names no issue. Write `Fixes #123`, or open an issue first.")
    else:
        issue = get(f"/issues/{numbers[0]}")
        if issue is None or "pull_request" in issue:
            out.append(f"#{numbers[0]} is not an issue.")
        elif author not in [a["login"] for a in issue["assignees"]]:
            out.append(f"#{numbers[0]} is not assigned to you. Comment there with your plan, and wait to be assigned.")

    for title in SECTIONS:
        found = re.search(rf"^##\s*{re.escape(title)}\s*$(.*?)(?=^##\s|^- \[|\Z)", body, re.M | re.S)
        if found is None or len(found[1].strip()) < SHORTEST.get(title, 40):
            out.append(f'The section "{title}" is missing or too short.')

    if len(re.findall(r"^- \[[xX]\]", body, re.M)) < 3:
        out.append("Not every box at the end is ticked.")

    others = [p["number"] for p in get("/pulls?state=open&per_page=100") or []
              if p["user"]["login"] == author and p["number"] != pr["number"]]
    if others:
        out.append("You have another pull request open: " + ", ".join(f"#{n}" for n in others) + ".")
    return out


def api(path):
    request = urllib.request.Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}{path}",
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return None
        raise


def main():
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
        pr = json.load(f)["pull_request"]
    if pr["author_association"] in TRUSTED or pr["user"]["type"] == "Bot":
        print("Not an outside contribution: nothing to check.")
        return 0
    if any(label["name"] == "trivial" for label in pr["labels"]):
        print("Marked trivial by the maintainer: nothing to check.")
        return 0
    found = problems(pr, api)
    text = "This pull request follows CONTRIBUTING.md.\n"
    if found:
        text = "Before this can be reviewed:\n\n" + "".join(f"- {p}\n" for p in found)
        text += "\nEdit the description and the check runs again. See CONTRIBUTING.md.\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
