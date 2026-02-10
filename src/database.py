import sqlite3
import os
import time

DB_PATH = "src/alerts.db"

def init_db():
    """Initialize the database and create the alerts table if it doesn't exist."""
    # Ensure src directory exists for DB (handled by path usually, but good to be safe)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Enable Write-Ahead Logging for concurrency
    try:
        cursor.execute("PRAGMA journal_mode=WAL;")
    except:
        pass
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            level TEXT NOT NULL,
            type TEXT NOT NULL,
            message TEXT NOT NULL,
            risk_score INTEGER DEFAULT 0,
            severity TEXT DEFAULT 'INFO',
            is_read INTEGER DEFAULT 0
        )
    ''')
    
    # Simple migration for existing DB
    try:
        cursor.execute("ALTER TABLE alerts ADD COLUMN risk_score INTEGER DEFAULT 0")
        cursor.execute("ALTER TABLE alerts ADD COLUMN severity TEXT DEFAULT 'INFO'")
    except sqlite3.OperationalError:
        pass # Columns likely exist
    
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")

def log_alert(level, alert_type, message, risk_score=0, severity="INFO"):
    """Insert a new alert into the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO alerts (timestamp, level, type, message, risk_score, severity)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (time.time(), level, alert_type, message, risk_score, severity))
    
    conn.commit()
    conn.close()

def get_recent_alerts(limit=50):
    """Retrieve recent alerts."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row # Access columns by name
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM alerts 
        ORDER BY timestamp DESC 
        LIMIT ?
    ''', (limit,))
    
    rows = cursor.fetchall()
    conn.close()
    
    alerts = []
    for row in rows:
        alerts.append(dict(row))
    return alerts

if __name__ == "__main__":
    init_db()
