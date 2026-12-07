# MCP tool audit

The server is `python -m voice.mcp_server` (FastMCP, stdio). Each agent turn starts a new server, calls `list_tools`, and executes the model's calls through that session. The tool result text is sent back to the model before the final reply (`src/voice/agent.py`).

Discovery on 2026-12-05 returned these ten names: `add_task`, `calculate`, `complete_task`, `list_messages`, `list_tasks`, `list_timers`, `search_docs`, `send_message`, `set_timer`, `weather`.

| Tool | Storage | Side effect | Checked |
| --- | --- | --- | --- |
| `calculate` | None. `ast` arithmetic only. | None. | `6*7` returned `42`. Missing arguments set `isError`. |
| `add_task`, `list_tasks`, `complete_task` | SQLite `data/voice.sqlite`, table `tasks`. | Inserts or updates a row. | Voice turn added task 5. `complete_task(99999)` returned `no such task`. |
| `set_timer`, `list_timers` | SQLite table `timers`. | Inserts a row. Does not sleep and does not fire. | A unit test stored a 30-second timer in under one second. The text eval stored a 5-second tea timer. |
| `send_message`, `list_messages` | SQLite table `messages`. | Inserts a local outbox row. No mail or chat provider. | Unit test checked the queued wording. No live send. |
| `weather` | Open-Meteo geocoding and forecast. No API key. | External HTTP. | `Berlin: -1.0 C` in `results/runs/eval.json`. |
| `search_docs` | In-memory Chroma index of 48 notes. | None. | Used by the voice retrieval turn and the text turns. |

Unknown tool `not_a_tool` returned `isError` with `Unknown tool: not_a_tool`. Pytest covers the same discovery, the calculator, a missing argument, and the unknown name.

The model can still answer without a tool. The conversation turn did that. A tool failure is not rewritten into a success by the server: `complete_task` returns `no such task`, and the spoken reply said there is no task 99999.
