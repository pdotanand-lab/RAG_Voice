"""
In-memory session management for conversational context.
"""
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import threading


class SessionStore:
    """
    In-memory session store for managing conversation history.
    Thread-safe implementation with automatic session expiration.
    """

    def __init__(self, session_ttl_minutes: int = 60):
        """
        Initialize the session store.

        Args:
            session_ttl_minutes: Time-to-live for sessions in minutes
        """
        self.sessions: Dict[str, Dict] = {}
        self.session_ttl = timedelta(minutes=session_ttl_minutes)
        self.lock = threading.RLock()

    def create_session(self, session_id: str) -> Dict:
        """
        Create a new session.

        Args:
            session_id: Unique session identifier

        Returns:
            Session data dictionary
        """
        with self.lock:
            session_data = {
                "session_id": session_id,
                "created_at": datetime.now(),
                "last_accessed": datetime.now(),
                "messages": [],
                "metadata": {}
            }
            self.sessions[session_id] = session_data
            return session_data

    def get_session(self, session_id: str) -> Optional[Dict]:
        """
        Get session data by ID.

        Args:
            session_id: Session identifier

        Returns:
            Session data or None if not found
        """
        with self.lock:
            session = self.sessions.get(session_id)
            if session:
                # Update last accessed time
                session["last_accessed"] = datetime.now()
                return session
            return None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Add a message to session history.

        Args:
            session_id: Session identifier
            role: Message role ('user' or 'assistant')
            content: Message content
            metadata: Optional message metadata
        """
        with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                session = self.create_session(session_id)

            message = {
                "role": role,
                "content": content,
                "timestamp": datetime.now(),
                "metadata": metadata or {}
            }
            session["messages"].append(message)
            session["last_accessed"] = datetime.now()

    def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """
        Get message history for a session.

        Args:
            session_id: Session identifier
            limit: Optional limit on number of messages

        Returns:
            List of messages
        """
        with self.lock:
            session = self.sessions.get(session_id)
            if not session:
                return []

            messages = session["messages"]
            if limit:
                return messages[-limit:]
            return messages

    def update_metadata(
        self,
        session_id: str,
        metadata: Dict
    ) -> None:
        """
        Update session metadata.

        Args:
            session_id: Session identifier
            metadata: Metadata to update/merge
        """
        with self.lock:
            session = self.sessions.get(session_id)
            if session:
                session["metadata"].update(metadata)
                session["last_accessed"] = datetime.now()

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was deleted, False if not found
        """
        with self.lock:
            if session_id in self.sessions:
                del self.sessions[session_id]
                return True
            return False

    def cleanup_expired(self) -> int:
        """
        Remove expired sessions.

        Returns:
            Number of sessions removed
        """
        with self.lock:
            now = datetime.now()
            expired = [
                sid for sid, session in self.sessions.items()
                if now - session["last_accessed"] > self.session_ttl
            ]

            for sid in expired:
                del self.sessions[sid]

            return len(expired)

    def get_active_count(self) -> int:
        """
        Get count of active sessions.

        Returns:
            Number of active sessions
        """
        with self.lock:
            return len(self.sessions)

    def clear_all(self) -> None:
        """
        Clear all sessions.
        """
        with self.lock:
            self.sessions.clear()


# Global session store instance
session_store = SessionStore()


# Simplified module-level functions for easy access
def get_history(session_id: str) -> list[dict]:
    """
    Get conversation history for a session.

    Args:
        session_id: Session identifier

    Returns:
        List of messages in format: [{"role": "user|assistant", "content": "..."}]
        Only includes role and content (strips timestamp and metadata)
    """
    messages = session_store.get_messages(session_id)
    # Return only role and content
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
    ]


def add_message(session_id: str, role: str, content: str) -> None:
    """
    Add a message to session history.

    Args:
        session_id: Session identifier
        role: Message role ('user' or 'assistant')
        content: Message content
    """
    session_store.add_message(session_id, role, content)


def clear_session(session_id: str) -> bool:
    """
    Clear/delete a session.

    Args:
        session_id: Session identifier

    Returns:
        True if session was deleted, False if not found
    """
    return session_store.delete_session(session_id)
