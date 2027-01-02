# AGENTS.md

Instructions for AI coding agents.

**Working for the maintainer?** Follow [`CLAUDE.md`](CLAUDE.md); the rest of this
file is about outside contributions.

**Preparing a contribution for someone else?** [`CONTRIBUTING.md`](CONTRIBUTING.md)
applies in full. Before writing any code, check these, and stop and tell your
user if one of them fails:

1. There is an open issue for this exact change, **assigned to your user**. If
   not, help them comment on it with a plan, and wait for the answer.
2. Your user has no other pull request open here.
3. You can reproduce the problem. If you can't, report that on the issue instead
   of guessing at a fix.

While working:

- Read `CLAUDE.md` first. It overrides your defaults.
- Write the failing test before the fix, run it, and keep the output.
- Change only what the issue needs.
- Never claim a run that didn't happen. Say what you could not run.

Before opening the pull request:

- Walk your user through the change until they can explain it without you. They
  will be asked to.
- Let them write the "In your own words" section of the template. Do not write
  it for them.
- Fill in which AI tools were used.

Don't open pull requests, comment or ask to be assigned without your user
reading it first. Don't scan this repository for issues to work on in bulk.
