#!/usr/bin/env python3
"""
User Database - Manages user authentication
"""

import sqlite3
import hashlib
import uuid
from datetime import datetime
from typing import Optional, Dict
import os


class UserDatabase:
    """Manages user authentication and registration"""
    
    def __init__(self, db_path: str = "./data/users.db"):
        """Initialize database"""
        self.db_path = db_path
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Create tables
        self._create_tables()
    
    def _create_tables(self):
        """Create user tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                department TEXT,
                created_at TEXT NOT NULL,
                last_login TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        """)
        
        conn.commit()
        conn.close()
    
    def _hash_password(self, password: str) -> str:
        """Hash password using SHA-256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def register_user(
        self,
        email: str,
        password: str,
        full_name: str,
        role: str,
        department: str = None
    ) -> Dict:
        """
        Register a new user
        
        Args:
            email: User's email
            password: Plain text password
            full_name: User's full name
            role: 'student' or 'lecturer'
            department: Optional department
        
        Returns:
            Dictionary with user_id or error
        """
        # Validate role
        if role not in ['student', 'lecturer']:
            return {"success": False, "error": "Role must be 'student' or 'lecturer'"}
        
        # Check if email already exists
        if self.get_user_by_email(email):
            return {"success": False, "error": "Email already registered"}
        
        # Create user
        user_id = str(uuid.uuid4())
        password_hash = self._hash_password(password)
        created_at = datetime.now().isoformat()
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO users (user_id, email, password_hash, full_name, role, department, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user_id, email, password_hash, full_name, role, department, created_at))
            
            conn.commit()
            conn.close()
            
            return {
                "success": True,
                "user_id": user_id,
                "email": email,
                "role": role
            }
        
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def authenticate(self, email: str, password: str) -> Optional[Dict]:
        """
        Authenticate user
        
        Args:
            email: User's email
            password: Plain text password
        
        Returns:
            User dictionary if successful, None otherwise
        """
        password_hash = self._hash_password(password)
        
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM users
            WHERE email = ? AND password_hash = ?
        """, (email, password_hash))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            # Update last login
            self._update_last_login(dict(row)['user_id'])
            
            return {
                "user_id": row['user_id'],
                "email": row['email'],
                "full_name": row['full_name'],
                "role": row['role'],
                "department": row['department']
            }
        
        return None
    
    def get_user_by_email(self, email: str) -> Optional[Dict]:
        """Get user by email"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        """Get user by ID"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def _update_last_login(self, user_id: str):
        """Update user's last login time"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE users
            SET last_login = ?
            WHERE user_id = ?
        """, (datetime.now().isoformat(), user_id))
        
        conn.commit()
        conn.close()
    
    def create_session(self, user_id: str) -> str:
        """Create a new session for user"""
        session_id = str(uuid.uuid4())
        created_at = datetime.now().isoformat()
        # Session expires in 7 days
        from datetime import timedelta
        expires_at = (datetime.now() + timedelta(days=7)).isoformat()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO sessions (session_id, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
        """, (session_id, user_id, created_at, expires_at))
        
        conn.commit()
        conn.close()
        
        return session_id
    
    def validate_session(self, session_id: str) -> Optional[Dict]:
        """Validate session and return user"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT u.* FROM users u
            JOIN sessions s ON u.user_id = s.user_id
            WHERE s.session_id = ? AND s.expires_at > ?
        """, (session_id, datetime.now().isoformat()))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def delete_session(self, session_id: str):
        """Delete session (logout)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        
        conn.commit()
        conn.close()


# Test
if __name__ == "__main__":
    db = UserDatabase("./data/users_test.db")
    
    # Test registration
    print("Testing registration...")
    result = db.register_user(
        email="student@test.com",
        password="password123",
        full_name="Test Student",
        role="student",
        department="Computer Science"
    )
    print(f"Registration: {result}")
    
    # Test authentication
    print("\nTesting authentication...")
    user = db.authenticate("student@test.com", "password123")
    print(f"Authentication: {user}")
    
    # Test wrong password
    print("\nTesting wrong password...")
    user = db.authenticate("student@test.com", "wrongpassword")
    print(f"Wrong password: {user}")
    
    print("\n✅ Database tests complete!")
