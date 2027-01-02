"""python3 -m unittest discover -s .github/scripts"""

import unittest

import check_pr

GOOD = """Fixes #7

## What was wrong, and why this fixes it
The cursor was freed while a read still used it; it is now freed after.

## In your own words
<!-- a hint -->
I also thought about blocking in close(), but that would freeze the loop.

## Proof
before: 1 failed. after: 12 passed. Full output is in the details below.

## AI tools used
None

- [x] a
- [X] b
- [x] c
"""


def pr(body=GOOD):
    return {"number": 9, "body": body, "user": {"login": "ann"}}


def api(assignees=("ann",), pulls=(), issue=True):
    def get(path):
        if path.startswith("/issues/"):
            return {"assignees": [{"login": a} for a in assignees]} if issue else None
        return [{"number": n, "user": {"login": who}} for n, who in pulls]
    return get


class CheckPr(unittest.TestCase):
    def test_a_complete_one_passes(self):
        self.assertEqual(check_pr.problems(pr(), api(pulls=[(9, "ann"), (8, "bob")])), [])
        self.assertEqual(check_pr.problems(pr(GOOD.replace("\n", "\r\n")), api()), [])

    def test_each_rule_is_enforced(self):
        cases = {
            "names no issue": (GOOD.replace("Fixes #7", ""), api()),
            "is not an issue": (GOOD, api(issue=False)),
            "not assigned to you": (GOOD, api(assignees=["bob"])),
            '"In your own words" is missing': (GOOD.replace("I also thought about blocking in close(), but that would freeze the loop.", ""), api()),
            '"AI tools used" is missing': (GOOD.replace("None", ""), api()),
            '"Proof" is missing': (GOOD.replace("## Proof", "## Verification"), api()),
            "Not every box": (GOOD.replace("[X] b", "[ ] b"), api()),
            "another pull request open: #8": (GOOD, api(pulls=[(8, "ann")])),
        }
        for expected, (body, get) in cases.items():
            with self.subTest(expected):
                found = check_pr.problems(pr(body), get)
                self.assertEqual(len(found), 1, found)
                self.assertIn(expected, found[0])

    def test_the_untouched_template_fails_everything(self):
        with open(".github/PULL_REQUEST_TEMPLATE.md", encoding="utf-8") as f:
            template = f.read()
        self.assertEqual(len(check_pr.problems(pr(template), api())), 6)
        self.assertEqual(len(check_pr.problems(pr(None), api())), 6)
        for title in check_pr.SECTIONS:
            self.assertIn(f"## {title}\n", template)


if __name__ == "__main__":
    unittest.main()
