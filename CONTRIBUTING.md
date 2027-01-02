# Contributing to Flats

Help is welcome, and so are AI tools: Flats is built with them. What isn't
welcome is a change nobody has understood. Reviewing one takes longer than
writing it did.

## The short version

1. **Start with an issue, and ask for it.** Comment with how you plan to fix it,
   and wait to be assigned. A pull request without an assigned issue is closed,
   except for typos.
2. **One open pull request at a time.** Open the next when it is merged or
   closed.
3. **Show the problem first.** A bug fix needs a test that fails without it.
   Paste both runs: failing before, passing after.
4. **Explain it yourself.** Say why this fix, what else you considered, and what
   it could break. Expect questions, and answer them in your own words.
5. **Say which AI tools you used**, and for what. It won't count against you.
   Hiding it will.

Read [`CLAUDE.md`](CLAUDE.md) before writing code. It has the scope and the
rules, which hold for people and agents alike. The ones that stop most
pull requests:

- no new runtime dependencies;
- no `unwrap()` in library code;
- `unsafe` only where it is allowed, each block with a `// SAFETY:` comment;
- a change to a file format bumps its version and still reads the old one.

## What will be closed without a review

- No assigned issue, or the template left empty.
- A test that passes without the fix, or claims of runs that didn't happen.
- Refactors, renames and style changes nobody asked for.
- Several changes in one pull request.
- Replies pasted from a model that don't answer the question.

Closing one is not a judgment of you. Come back with an issue and a plan.

## Before you open it

```sh
cargo fmt --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
```

If you changed an SDK, run its tests too: the commands are in the
[README](README.md#building-and-testing). How everything is tested is in
[`docs/testing.md`](docs/testing.md).

## License

Contributions are under [Apache-2.0](LICENSE), like the rest of Flats.
