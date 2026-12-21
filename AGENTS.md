# RepoMind Agent Rules

Project: RepoMind, a RAG system for asking questions about a Python repo.
- Do one phase at a time. Show a plan and wait for my approval.
- Use plain Python. No LangChain, LangGraph, agents or Neo4j.
- Keep files small and add type hints and short comments.
- Write pytest tests for each module and run them.
- Never hardcode API keys. Read them from .env and gitignore it.
- Never invent evaluation numbers or labels.
- After each phase, explain the code to me and ask me 3 questions about it.
