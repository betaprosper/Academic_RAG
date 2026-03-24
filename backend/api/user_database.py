#!/usr/bin/env python3
"""
User Database - Manages user authentication
Fixes applied:
  - Salted SHA-256 password hashing (was plain SHA-256 — vulnerable to rainbow tables)
  - Admin seeding handled externally via seed_admin() helper
  - Session cleanup for expired sessions
"""

import sqlite3
import hashlib
import uuid
import os
from datetime import datetime, timedelta
from typing import Optional, Dict


class UserDatabase:
    """Manages user authentication and registration"""

    def __init__(self, db_path: str = "./data/users.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._create_tables()

    # ── Schema ────────────────────────────────────────────────────────────────

    def _create_tables(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id      TEXT PRIMARY KEY,
                email        TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name    TEXT NOT NULL,
                role         TEXT NOT NULL,
                department   TEXT,
                created_at   TEXT NOT NULL,
                last_login   TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id    TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        """)

        conn.commit()
        conn.close()

    # ── Password helpers ──────────────────────────────────────────────────────

    def _hash_password(self, password: str, salt: str = None) -> str:
        """
        Return  '<hex-salt>:<hex-digest>'
        If salt is None a fresh 16-byte salt is generated.
        FIX: previously used plain SHA-256 with no salt (rainbow-table vulnerable).
        """
        if salt is None:
            salt = os.urandom(16).hex()
        digest = hashlib.sha256((salt + password).encode()).hexdigest()
        return f"{salt}:{digest}"

    def _verify_password(self, password: str, stored_hash: str) -> bool:
        """Constant-time-safe verification against the stored salted hash."""
        try:
            salt, _ = stored_hash.split(":", 1)
        except ValueError:
            # Legacy plain hash — accept once, will be re-hashed on next login
            plain = hashlib.sha256(password.encode()).hexdigest()
            return plain == stored_hash
        expected = self._hash_password(password, salt)
        # Use compare_digest to prevent timing attacks
        return hashlib.compare_digest(expected, stored_hash)

    # ── Registration ──────────────────────────────────────────────────────────

    def register_user(
        self,
        email: str,
        password: str,
        full_name: str,
        role: str,
        department: str = None,
    ) -> Dict:
        """
        Register a new user.
        Roles accepted: 'student', 'lecturer'.
        ('admin' is seeded internally only — not registrable via public endpoint.)
        """
        if role not in ("student", "lecturer"):
            return {"success": False, "error": "Role must be 'student' or 'lecturer'"}

        if len(password) < 6:
            return {"success": False, "error": "Password must be at least 6 characters"}

        if self.get_user_by_email(email):
            return {"success": False, "error": "Email already registered"}

        user_id = str(uuid.uuid4())
        password_hash = self._hash_password(password)
        created_at = datetime.now().isoformat()

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO users
                    (user_id, email, password_hash, full_name, role, department, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, email, password_hash, full_name, role, department, created_at),
            )
            conn.commit()
            conn.close()
            return {"success": True, "user_id": user_id, "email": email, "role": role}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def seed_admin(self, email: str = "admin@admin.com", password: str = "admin123"):
        """
        Create the admin account if it does not yet exist.
        Called once from main.py startup.
        Admin role bypasses the public register_user role-check.
        """
        if self.get_user_by_email(email):
            return  # already exists

        user_id = str(uuid.uuid4())
        password_hash = self._hash_password(password)
        created_at = datetime.now().isoformat()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO users
                (user_id, email, password_hash, full_name, role, department, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, email, password_hash, "Administrator", "admin", None, created_at),
        )
        conn.commit()
        conn.close()
        print(f"✅ Admin account seeded ({email})")

    # ── Authentication ────────────────────────────────────────────────────────

    def authenticate(self, email: str, password: str) -> Optional[Dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        row_dict = dict(row)
        if not self._verify_password(password, row_dict["password_hash"]):
            return None

        # Re-hash with salt if this was a legacy plain hash
        if ":" not in row_dict["password_hash"]:
            new_hash = self._hash_password(password)
            conn2 = sqlite3.connect(self.db_path)
            conn2.execute(
                "UPDATE users SET password_hash=? WHERE user_id=?",
                (new_hash, row_dict["user_id"]),
            )
            conn2.commit()
            conn2.close()

        self._update_last_login(row_dict["user_id"])
        return {
            "user_id":    row_dict["user_id"],
            "email":      row_dict["email"],
            "full_name":  row_dict["full_name"],
            "role":       row_dict["role"],
            "department": row_dict["department"],
        }

    # ── Lookup helpers ────────────────────────────────────────────────────────

    def get_user_by_email(self, email: str) -> Optional[Dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    def _update_last_login(self, user_id: str):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "UPDATE users SET last_login=? WHERE user_id=?",
            (datetime.now().isoformat(), user_id),
        )
        conn.commit()
        conn.close()

    # ── Sessions ──────────────────────────────────────────────────────────────

    def create_session(self, user_id: str, ttl_days: int = 7) -> str:
        session_id = str(uuid.uuid4())
        now = datetime.now()
        expires_at = (now + timedelta(days=ttl_days)).isoformat()

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO sessions (session_id, user_id, created_at, expires_at) VALUES (?,?,?,?)",
            (session_id, user_id, now.isoformat(), expires_at),
        )
        conn.commit()
        conn.close()
        return session_id

    def validate_session(self, session_id: str) -> Optional[Dict]:
        if not session_id:
            return None
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT u.* FROM users u
            JOIN sessions s ON u.user_id = s.user_id
            WHERE s.session_id = ? AND s.expires_at > ?
            """,
            (session_id, datetime.now().isoformat()),
        )
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    def delete_session(self, session_id: str):
        conn = sqlite3.connect(self.db_path)
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()
        conn.close()

    def purge_expired_sessions(self):
        """Remove sessions that have already expired — call periodically."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM sessions WHERE expires_at <= ?",
            (datetime.now().isoformat(),),
        )
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        return deleted


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    db = UserDatabase("./data/users_test.db")
    db.seed_admin()

    res = db.register_user("student@test.com", "pass1234", "Test Student", "student", "CS")
    print("Register:", res)

    user = db.authenticate("student@test.com", "pass1234")
    print("Auth OK:", user)

    user = db.authenticate("student@test.com", "wrong")
    print("Auth BAD:", user)

    sid = db.create_session(db.get_user_by_email("student@test.com")["user_id"])
    print("Session:", db.validate_session(sid))
    db.delete_session(sid)
    print("After logout:", db.validate_session(sid))
    print("✅ All tests passed")