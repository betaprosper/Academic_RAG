#!/usr/bin/env python3
"""
Analytics Database - Complete tracking for all dashboards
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
                query_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                user_name TEXT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                confidence TEXT,
                sources_count INTEGER,
                response_time_ms INTEGER,
                timestamp TEXT NOT NULL,
                course_id TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS student_ratings (
                rating_id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL,
                student_name TEXT,
                rated_by TEXT NOT NULL,
                rater_name TEXT,
                rating INTEGER NOT NULL,
                comments TEXT,
                timestamp TEXT NOT NULL
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS content_uploads (
                upload_id TEXT PRIMARY KEY,
                uploaded_by TEXT NOT NULL,
                uploader_name TEXT,
                file_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                course_id TEXT NOT NULL,
                upload_date TEXT NOT NULL,
                chunks_created INTEGER
            )
        """)
        
        conn.commit()
        conn.close()
    
    def log_query(self, user_id, user_name, question, answer, confidence, sources_count, response_time_ms, course_id=None):
        query_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO query_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (query_id, user_id, user_name, question, answer, confidence,
              sources_count, response_time_ms, datetime.now().isoformat(), course_id))
        conn.commit()
        conn.close()
        return query_id
    
    def rate_student(self, student_id, student_name, rated_by, rater_name, rating, comments=None):
        rating_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO student_ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (rating_id, student_id, student_name, rated_by, rater_name,
              rating, comments, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return rating_id
    
    def log_upload(self, uploaded_by, uploader_name, file_name, file_type, course_id, chunks_created):
        upload_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO content_uploads VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (upload_id, uploaded_by, uploader_name, file_name, file_type,
              course_id, datetime.now().isoformat(), chunks_created))
        conn.commit()
        conn.close()
        return upload_id
    
    def get_student_stats(self, student_id):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) as total FROM query_history WHERE user_id = ?", (student_id,))
        total_queries = cursor.fetchone()['total']
        
        cursor.execute("""
            SELECT question, timestamp, confidence, sources_count
            FROM query_history WHERE user_id = ?
            ORDER BY timestamp DESC LIMIT 10
        """, (student_id,))
        recent_queries = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute("""
            SELECT question, COUNT(*) as count
            FROM query_history WHERE user_id = ?
            GROUP BY LOWER(SUBSTR(question, 1, 50))
            ORDER BY count DESC LIMIT 5
        """, (student_id,))
        frequent_topics = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute("""
            SELECT 
                SUM(CASE WHEN confidence = 'high' THEN 1 ELSE 0 END) as high,
                SUM(CASE WHEN confidence = 'medium' THEN 1 ELSE 0 END) as medium,
                SUM(CASE WHEN confidence = 'low' THEN 1 ELSE 0 END) as low
            FROM query_history WHERE user_id = ?
        """, (student_id,))
        confidence_stats = dict(cursor.fetchone())
        
        cursor.execute("""
            SELECT AVG(rating) as avg_rating, COUNT(*) as rating_count
            FROM student_ratings WHERE student_id = ?
        """, (student_id,))
        rating_stats = dict(cursor.fetchone())
        
        cursor.execute("""
            SELECT rating, comments, rater_name, timestamp
            FROM student_ratings WHERE student_id = ?
            ORDER BY timestamp DESC LIMIT 5
        """, (student_id,))
        recent_ratings = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            "total_queries": total_queries,
            "recent_queries": recent_queries,
            "frequent_topics": frequent_topics,
            "confidence_stats": confidence_stats,
            "avg_rating": round(rating_stats['avg_rating'] or 0, 1),
            "rating_count": rating_stats['rating_count'],
            "recent_ratings": recent_ratings
        }
    
    def get_teacher_stats(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(DISTINCT user_id) as count FROM query_history")
        total_students = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM query_history")
        total_queries = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM query_history WHERE DATE(timestamp) = DATE('now')")
        queries_today = cursor.fetchone()['count']
        
        cursor.execute("""
            SELECT question, COUNT(*) as count FROM query_history
            GROUP BY LOWER(SUBSTR(question, 1, 100))
            ORDER BY count DESC LIMIT 10
        """)
        popular_questions = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute("""
            SELECT question, user_name, timestamp, confidence FROM query_history
            WHERE confidence = 'low' ORDER BY timestamp DESC LIMIT 15
        """)
        difficult_queries = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute("""
            SELECT user_name, question, timestamp, confidence FROM query_history
            ORDER BY timestamp DESC LIMIT 20
        """)
        recent_activity = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute("""
            SELECT COUNT(DISTINCT user_id) as count FROM query_history
            WHERE timestamp >= datetime('now', '-7 days')
        """)
        active_students = cursor.fetchone()['count']
        
        cursor.execute("""
            SELECT user_id, user_name, COUNT(*) as query_count,
                   MAX(timestamp) as last_active
            FROM query_history
            GROUP BY user_id ORDER BY query_count DESC LIMIT 20
        """)
        student_list = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            "total_students": total_students,
            "total_queries": total_queries,
            "queries_today": queries_today,
            "active_students": active_students,
            "popular_questions": popular_questions,
            "difficult_queries": difficult_queries,
            "recent_activity": recent_activity,
            "student_list": student_list
        }
    
    def get_admin_stats(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) as count FROM query_history")
        total_queries = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(DISTINCT user_id) as count FROM query_history")
        total_students = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM content_uploads")
        total_uploads = cursor.fetchone()['count']
        
        cursor.execute("SELECT SUM(chunks_created) as total FROM content_uploads")
        total_chunks = cursor.fetchone()['total'] or 0
        
        cursor.execute("""
            SELECT DATE(timestamp) as date, COUNT(*) as count
            FROM query_history
            WHERE timestamp >= datetime('now', '-7 days')
            GROUP BY DATE(timestamp) ORDER BY date
        """)
        queries_by_day = [dict(row) for row in cursor.fetchall()]
        
        cursor.execute("""
            SELECT confidence, COUNT(*) as count
            FROM query_history GROUP BY confidence
        """)
        confidence_dist = {row['confidence']: row['count'] for row in cursor.fetchall()}
        
        cursor.execute("""
            SELECT file_name, uploader_name, upload_date, chunks_created, course_id
            FROM content_uploads ORDER BY upload_date DESC LIMIT 10
        """)
        recent_uploads = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            "total_queries": total_queries,
            "total_students": total_students,
            "total_uploads": total_uploads,
            "total_chunks": total_chunks,
            "queries_by_day": queries_by_day,
            "confidence_distribution": confidence_dist,
            "recent_uploads": recent_uploads
        }


analytics_db = AnalyticsDatabase()
