# Rules for Claude Code

Read PLAN.md for the project plan. I am building this to learn it fully and explain it in interviews. Build fast now; I study LEARNING.md afterwards.

## How to work: fast build mode

1. Build what I ask for without waiting for "go". No long explanations and no quiz questions.
2. Make sensible decisions yourself, and record them briefly in LEARNING.md so I can study them later: what we built, key concepts, decisions, problems, limitations and 3 interview questions with short answers.
3. Stop only for a security risk, a paid service, or a failure you cannot fix.
4. After each part, run all tests and show the real output. Never claim something works without running it.
5. Commit locally after each part. Never push.
6. Never open or print .env. Make no real Groq calls unless I ask; use fakes in tests.

## Code rules

- Follow the design rules in section 2 of PLAN.md.
- Prefer simple, readable code with type hints. Avoid clever shortcuts.
- Ask before adding a library that is not in PLAN.md, and explain why it is needed.
- Never put API keys in code. Use .env, and keep .env in .gitignore.
- All data is synthetic. Never invent metrics or results in the README.
