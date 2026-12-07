"""Tool implementations shared by the MCP server and the tests."""

from __future__ import annotations

import ast
import os
import sqlite3
from pathlib import Path

import httpx

from voice.rag import hybrid_search

_DB = Path(os.environ.get("VOICE_DB", "data/voice.sqlite"))


def database() -> sqlite3.Connection:
    _DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(_DB)
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY, title TEXT, done INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS timers (id INTEGER PRIMARY KEY, label TEXT, seconds INTEGER);
        CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, recipient TEXT, body TEXT);
        """
    )
    return connection


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression using plus, minus, multiply, divide, and parentheses."""
    tree = ast.parse(expression, mode="eval")
    return str(_eval(tree.body))


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("only arithmetic is allowed")


def add_task(title: str) -> str:
    """Store a task and return its id."""
    connection = database()
    try:
        cursor = connection.execute("INSERT INTO tasks (title) VALUES (?)", (title,))
        connection.commit()
        return f"task {cursor.lastrowid}"
    finally:
        connection.close()


def list_tasks() -> str:
    """List stored tasks."""
    connection = database()
    try:
        rows = connection.execute("SELECT id, title, done FROM tasks ORDER BY id").fetchall()
    finally:
        connection.close()
    if not rows:
        return "no tasks"
    return "\n".join(f"{row[0]}. {row[1]} ({'done' if row[2] else 'open'})" for row in rows)


def complete_task(task_id: int) -> str:
    """Mark a task done."""
    connection = database()
    try:
        cursor = connection.execute("UPDATE tasks SET done = 1 WHERE id = ?", (task_id,))
        connection.commit()
        return "updated" if cursor.rowcount else "no such task"
    finally:
        connection.close()


def set_timer(label: str, seconds: int) -> str:
    """Record a timer. The value is stored. It does not block the request."""
    connection = database()
    try:
        cursor = connection.execute("INSERT INTO timers (label, seconds) VALUES (?, ?)", (label, seconds))
        connection.commit()
        return f"timer {cursor.lastrowid} for {seconds}s ({label})"
    finally:
        connection.close()


def list_timers() -> str:
    """List recorded timers."""
    connection = database()
    try:
        rows = connection.execute("SELECT id, label, seconds FROM timers ORDER BY id").fetchall()
    finally:
        connection.close()
    if not rows:
        return "no timers"
    return "\n".join(f"{row[0]}. {row[1]} {row[2]}s" for row in rows)


def send_message(recipient: str, body: str) -> str:
    """Store an outgoing message in the local outbox."""
    connection = database()
    try:
        cursor = connection.execute("INSERT INTO messages (recipient, body) VALUES (?, ?)", (recipient, body))
        connection.commit()
        return f"message {cursor.lastrowid} queued for {recipient}"
    finally:
        connection.close()


def list_messages() -> str:
    """List queued messages."""
    connection = database()
    try:
        rows = connection.execute("SELECT id, recipient, body FROM messages ORDER BY id").fetchall()
    finally:
        connection.close()
    if not rows:
        return "outbox empty"
    return "\n".join(f"{row[0]}. to {row[1]}: {row[2]}" for row in rows)


def weather(city: str) -> str:
    """Current temperature for a city from Open-Meteo. No API key."""
    geo = httpx.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=20,
    )
    geo.raise_for_status()
    results = geo.json().get("results") or []
    if not results:
        return f"no location named {city}"
    place = results[0]
    forecast = httpx.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,weather_code",
        },
        timeout=20,
    )
    forecast.raise_for_status()
    current = forecast.json().get("current", {})
    return f"{place['name']}: {current.get('temperature_2m')} C"


def search_docs(query: str) -> str:
    """Retrieve technical notes with the hybrid ranker. The reply cites the document id."""
    hits = hybrid_search(query, k=3)
    if not hits:
        return "no documents"
    return "\n".join(f"[{hit['id']}] {hit['text']}" for hit in hits)
