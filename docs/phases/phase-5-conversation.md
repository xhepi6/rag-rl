# Phase 5 — Conversation and advanced answering

**Goal:** the assistant holds a conversation and handles complex questions, using only API calls (no server-side models).

## Scope

- **Multi-turn** (#30): chat history in the session; condense follow-ups into standalone queries before retrieval.
- **Query rewriting** (#29): multi-query and Albanian rewrite of English questions; automatic year filters from the question.
- **Agentic retrieval** (#31): the LLM calls search as a tool, with an iteration cap and citation tracking.
- **Cost guard:** per-question token budget and rate limits, since each feature adds LLM calls.

Each feature is evaluated on the golden set from Phase 4 and kept only if it helps.

## Issues touched

#29, #30, #31
