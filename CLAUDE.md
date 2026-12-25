# Rules for Claude Code

Read PLAN.md for the project plan. I am building this to learn it fully and explain it in interviews. My understanding matters more than speed.

## How to work

1. Do only the step I ask for. Never start the next step or phase on your own.
2. **Before coding**, explain in simple English:
   - what we are building and why it is needed
   - which files you will create or change
   - any new concept, with a small example
   - the main alternative, and why we are not using it

   Then wait for me to say "go".
3. Keep each step small: about 1 to 3 files.
4. **After coding**, explain:
   - what each file does, and each function's input, output and purpose
   - how the data flows through the code
   - what would break if the important parts were removed
   - the command to run it myself, and the output I should expect
5. Run the tests and show me the real output. Never claim something works without running it.
6. Add the step to LEARNING.md: what we built, key concepts, design decisions, problems we hit, and 3 interview questions with short answers.
7. End with 3 questions to check my understanding. Wait for my answers and correct me honestly.
8. Suggest a commit message. I will make the commit myself.

## Code rules

- Follow the design rules in section 2 of PLAN.md.
- Prefer simple, readable code with type hints. Avoid clever shortcuts.
- Ask before adding a library that is not in PLAN.md, and explain why it is needed.
- Never put API keys in code. Use .env, and keep .env in .gitignore.
- All data is synthetic. Never invent metrics or results in the README.
