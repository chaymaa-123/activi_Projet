"""Partie C : Serveur MCP MaintiDoc (protocole streamable-http) pour l'historique et les tickets de maintenance."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

from mcp.server.mcpserver import MCPServer

DB_PATH = os.getenv("MAINTIDOC_MCP_DB", "maintidoc_maintenance.db")
MCP_HOST = os.getenv("MAINTIDOC_MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MAINTIDOC_MCP_PORT", "8000"))
_APPROVAL_SECRET = os.getenv("MAINTIDOC_APPROVAL_SECRET", "maintidoc-demo-secret-key")

AUTHORIZED_MCP_USERS = {
    "tech_demo": {"role": "technician", "groups": ["maintenance_general", "pompes", "cvc"]},
    "supervisor_demo": {"role": "supervisor", "groups": ["maintenance_general", "pompes", "cvc", "haute_tension"]},
    "admin": {"role": "admin", "groups": ["*"]},
}

mcp = MCPServer("maintidoc-maintenance")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_maintenance_db() -> None:
    """Initialise la base SQLite de démonstration (équipements, interventions et tickets)."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS interventions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            equipment_id TEXT NOT NULL,
            date TEXT NOT NULL,
            technician TEXT NOT NULL,
            summary TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            equipment_id TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            created_by TEXT NOT NULL,
            idempotency_key TEXT UNIQUE,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute("SELECT COUNT(*) FROM interventions")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO interventions (equipment_id, date, technician, summary, status) VALUES (?, ?, ?, ?, ?)",
            [
                ("pompe_a", "2026-10-12", "tech_01", "Remplacement du joint mécanique suite à micro-fuite.", "clôturée"),
                ("pompe_a", "2026-11-20", "tech_02", "Vérification capteur de pression et purge circuit.", "clôturée"),
                ("panneau_cmd_01", "2026-12-01", "tech_01", "Voyant orange défaut température signalé, réarmement effectué.", "à_surveiller"),
                ("compresseur_b", "2026-11-05", "tech_03", "Vidange huile et contrôle soupape de sécurité.", "clôturée"),
            ],
        )
    cur.execute("SELECT COUNT(*) FROM tickets")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            """
            INSERT INTO tickets (equipment_id, title, description, status, created_by, idempotency_key, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "panneau_cmd_01",
                    "Contrôle périodique voyant orange",
                    "Vérifier la sonde thermique lors de la prochaine ronde.",
                    "open",
                    "tech_demo",
                    "seed-ticket-001",
                    "2026-12-02T09:00:00Z",
                )
            ],
        )
    conn.commit()
    conn.close()


def _check_mcp_auth(user_id: str) -> dict[str, Any]:
    if user_id not in AUTHORIZED_MCP_USERS:
        raise PermissionError(f"Accès MCP refusé : utilisateur '{user_id}' non autorisé.")
    return AUTHORIZED_MCP_USERS[user_id]


def compute_approval_token(user_id: str, equipment_id: str, title: str, description: str) -> str:
    """Calcule un jeton d'approbation lié à l'utilisateur et au contenu exact du ticket."""
    payload = f"{user_id}|{equipment_id}|{title.strip()}|{description.strip()}|{_APPROVAL_SECRET}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@mcp.tool()
def get_equipment_history(equipment_id: str, user_id: str = "tech_demo") -> list[dict[str, Any]]:
    """Consulte l'historique des interventions de maintenance pour un équipement."""
    _check_mcp_auth(user_id)
    init_maintenance_db()
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, equipment_id, date, technician, summary, status FROM interventions WHERE equipment_id = ? ORDER BY date DESC",
        (equipment_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@mcp.tool()
def get_open_tickets(equipment_id: str, user_id: str = "tech_demo") -> list[dict[str, Any]]:
    """Liste les tickets de maintenance actuellement ouverts pour un équipement."""
    _check_mcp_auth(user_id)
    init_maintenance_db()
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, equipment_id, title, description, status, created_by, created_at FROM tickets WHERE equipment_id = ? AND status = 'open' ORDER BY id DESC",
        (equipment_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    user_id: str = "tech_demo",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Crée un ticket de maintenance uniquement si le jeton d'approbation humaine est valide."""
    _check_mcp_auth(user_id)
    init_maintenance_db()

    expected = compute_approval_token(user_id, equipment_id, title, description)
    if not approval_token or approval_token != expected:
        raise PermissionError(
            "Création refusée : approbation humaine manquante ou contenu modifié après validation."
        )

    idem = idempotency_key or expected
    conn = _get_conn()
    existing = conn.execute(
        "SELECT id, equipment_id, title, description, status, created_by, created_at FROM tickets WHERE idempotency_key = ?",
        (idem,),
    ).fetchone()
    if existing:
        conn.close()
        res = dict(existing)
        res["deduplicated"] = True
        return res

    now = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        """
        INSERT INTO tickets (equipment_id, title, description, status, created_by, idempotency_key, created_at)
        VALUES (?, ?, ?, 'open', ?, ?, ?)
        """,
        (equipment_id, title.strip(), description.strip(), user_id, idem, now),
    )
    conn.commit()
    ticket_id = cur.lastrowid
    conn.close()
    return {
        "id": ticket_id,
        "equipment_id": equipment_id,
        "title": title.strip(),
        "description": description.strip(),
        "status": "open",
        "created_by": user_id,
        "created_at": now,
        "deduplicated": False,
    }


if __name__ == "__main__":
    import uvicorn

    init_maintenance_db()
    uvicorn.run(mcp.streamable_http_app(), host=MCP_HOST, port=MCP_PORT, log_level="warning")
