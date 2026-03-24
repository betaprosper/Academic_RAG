#!/usr/bin/env python3
"""
Analytics Database - Complete tracking for all dashboards
Fixes applied:
  - None guards on all aggregate columns (rating_count, avg_rating, SUM, etc.)
  - Consistent safe dict conversion for every cursor.fetchone()
"""

import sqlite3
import os
import uuid
from datetime import datetime
from typing import Dict, List


class AnalyticsDatabase:
    def __init__(self, db_path: str = "./data/analytics.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._create_tables()

    def _create_tables(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS query_history (
                query_id         TEXT PRIMARY KEY,
                user_id          TEXT NOT NULL,
                user_name        TEXT,
                question         TEXT NOT NULL,
                answer           TEXT NOT NULL,
                confidence       TEXT,
                sources_count    INTEGER,
                response_time_ms INTEGER,
                timestamp        TEXT NOT NULL,
                course_id        TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS student_ratings (
                rating_id    TEXT PRIMARY KEY,
                student_id   TEXT NOT NULL,
                student_name TEXT,
                rated_by     TEXT NOT NULL,
                rater_name   TEXT,
                rating       INTEGER NOT NULL,
                comments     TEXT,
                timestamp    TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS content_uploads (
                upload_id     TEXT PRIMARY KEY,
                uploaded_by   TEXT NOT NULL,
                uploader_name TEXT,
                file_name     TEXT NOT NULL,
                file_type     TEXT NOT NULL,
                course_id     TEXT NOT NULL,
                upload_date   TEXT NOT NULL,
                chunks_created INTEGER
            )
        """)

        conn.commit()
        conn.close()

    # ── Write helpers ─────────────────────────────────────────────────────────

    def log_query(
        self, user_id, user_name, question, answer,
        confidence, sources_count, response_time_ms, course_id=None
    ):
        query_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO query_history VALUES (?,?,?,?,?,?,?,?,?,?)",
            (query_id, user_id, user_name, question, answer, confidence,
             sources_count, response_time_ms, datetime.now().isoformat(), course_id),
        )
        conn.commit()
        conn.close()
        return query_id

    def rate_student(self, student_id, student_name, rated_by, rater_name, rating, comments=None):
        rating_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO student_ratings VALUES (?,?,?,?,?,?,?,?)",
            (rating_id, student_id, student_name, rated_by, rater_name,
             rating, comments, datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
        return rating_id

    def log_upload(self, uploaded_by, uploader_name, file_name, file_type, course_id, chunks_created):
        upload_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO content_uploads VALUES (?,?,?,?,?,?,?,?)",
            (upload_id, uploaded_by, uploader_name, file_name, file_type,
             course_id, datetime.now().isoformat(), chunks_created),
        )
        conn.commit()
        conn.close()
        return upload_id

    # ── Read helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _fetchone_dict(cursor) -> dict:
        """Safe fetchone() → dict; returns {} instead of None if no row."""
        row = cursor.fetchone()
        return dict(row) if row else {}

    def get_student_stats(self, student_id: str) -> Dict:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT COUNT(*) as total FROM query_history WHERE user_id=?",
            (student_id,),
        )
        total_queries = (self._fetchone_dict(cursor).get("total") or 0)

        cursor.execute(
            """SELECT question, timestamp, confidence, sources_count
               FROM query_history WHERE user_id=?
               ORDER BY timestamp DESC LIMIT 10""",
            (student_id,),
        )
        recent_queries = [dict(r) for r in cursor.fetchall()]

        cursor.execute(
            """SELECT question, COUNT(*) as count
               FROM query_history WHERE user_id=?
               GROUP BY LOWER(SUBSTR(question,1,50))
               ORDER BY count DESC LIMIT 5""",
            (student_id,),
        )
        frequent_topics = [dict(r) for r in cursor.fetchall()]

        cursor.execute(
            """SELECT
                 SUM(CASE WHEN confidence='high'   THEN 1 ELSE 0 END) as high,
                 SUM(CASE WHEN confidence='medium' THEN 1 ELSE 0 END) as medium,
                 SUM(CASE WHEN confidence='low'    THEN 1 ELSE 0 END) as low
               FROM query_history WHERE user_id=?""",
            (student_id,),
        )
        raw_conf = self._fetchone_dict(cursor)
        confidence_stats = {
            "high":   raw_conf.get("high")   or 0,
            "medium": raw_conf.get("medium") or 0,
            "low":    raw_conf.get("low")    or 0,
        }

        cursor.execute(
            "SELECT AVG(rating) as avg_rating, COUNT(*) as rating_count FROM student_ratings WHERE student_id=?",
            (student_id,),
        )
        raw_rating = self._fetchone_dict(cursor)
        avg_rating   = raw_rating.get("avg_rating")   or 0.0   # FIX: was unguarded
        rating_count = raw_rating.get("rating_count") or 0     # FIX: was unguarded

        cursor.execute(
            """SELECT rating, comments, rater_name, timestamp
               FROM student_ratings WHERE student_id=?
               ORDER BY timestamp DESC LIMIT 5""",
            (student_id,),
        )
        recent_ratings = [dict(r) for r in cursor.fetchall()]

        conn.close()

        return {
            "total_queries":    total_queries,
            "recent_queries":   recent_queries,
            "frequent_topics":  frequent_topics,
            "confidence_stats": confidence_stats,
            "avg_rating":       round(float(avg_rating), 1),
            "rating_count":     int(rating_count),
            "recent_ratings":   recent_ratings,
        }

    def get_teacher_stats(self) -> Dict:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(DISTINCT user_id) as count FROM query_history")
        total_students = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute("SELECT COUNT(*) as count FROM query_history")
        total_queries = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute(
            "SELECT COUNT(*) as count FROM query_history WHERE DATE(timestamp)=DATE('now')"
        )
        queries_today = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute(
            """SELECT question, COUNT(*) as count FROM query_history
               GROUP BY LOWER(SUBSTR(question,1,100))
               ORDER BY count DESC LIMIT 10"""
        )
        popular_questions = [dict(r) for r in cursor.fetchall()]

        cursor.execute(
            """SELECT question, user_name, timestamp, confidence FROM query_history
               WHERE confidence='low' ORDER BY timestamp DESC LIMIT 15"""
        )
        difficult_queries = [dict(r) for r in cursor.fetchall()]

        cursor.execute(
            """SELECT user_name, question, timestamp, confidence FROM query_history
               ORDER BY timestamp DESC LIMIT 20"""
        )
        recent_activity = [dict(r) for r in cursor.fetchall()]

        cursor.execute(
            """SELECT COUNT(DISTINCT user_id) as count FROM query_history
               WHERE timestamp >= datetime('now','-7 days')"""
        )
        active_students = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute(
            """SELECT user_id, user_name, COUNT(*) as query_count, MAX(timestamp) as last_active
               FROM query_history
               GROUP BY user_id ORDER BY query_count DESC LIMIT 20"""
        )
        student_list = [dict(r) for r in cursor.fetchall()]

        conn.close()

        return {
            "total_students":    total_students,
            "total_queries":     total_queries,
            "queries_today":     queries_today,
            "active_students":   active_students,
            "popular_questions": popular_questions,
            "difficult_queries": difficult_queries,
            "recent_activity":   recent_activity,
            "student_list":      student_list,
        }

    def get_admin_stats(self) -> Dict:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) as count FROM query_history")
        total_queries = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute("SELECT COUNT(DISTINCT user_id) as count FROM query_history")
        total_students = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute("SELECT COUNT(*) as count FROM content_uploads")
        total_uploads = self._fetchone_dict(cursor).get("count") or 0

        cursor.execute("SELECT SUM(chunks_created) as total FROM content_uploads")
        total_chunks = self._fetchone_dict(cursor).get("total") or 0   # FIX: was "or 0" inline

        cursor.execute(
            """SELECT DATE(timestamp) as date, COUNT(*) as count
               FROM query_history
               WHERE timestamp >= datetime('now','-7 days')
               GROUP BY DATE(timestamp) ORDER BY date"""
        )
        queries_by_day = [dict(r) for r in cursor.fetchall()]

        cursor.execute(
            "SELECT confidence, COUNT(*) as count FROM query_history GROUP BY confidence"
        )
        confidence_dist = {
            (r["confidence"] or "unknown"): r["count"]
            for r in cursor.fetchall()
        }

        cursor.execute(
            """SELECT file_name, uploader_name, upload_date, chunks_created, course_id
               FROM content_uploads ORDER BY upload_date DESC LIMIT 10"""
        )
        recent_uploads = [dict(r) for r in cursor.fetchall()]

        conn.close()

        return {
            "total_queries":         total_queries,
            "total_students":        total_students,
            "total_uploads":         total_uploads,
            "total_chunks":          total_chunks,
            "queries_by_day":        queries_by_day,
            "confidence_distribution": confidence_dist,
            "recent_uploads":        recent_uploads,
        }


analytics_db = AnalyticsDatabase()