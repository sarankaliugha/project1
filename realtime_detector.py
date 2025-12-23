#!/usr/bin/env python3
"""
Real-Time Attack Detection for Cowrie SSH Honeypot Logs

- Tails the Cowrie JSON log file.
- Maps incoming JSON events to the ML feature shape.
- Calls AttackClassifier.predict_attack_type(...) and saves results.
- Implements run_interactive() (for main.py) and can be run standalone.
"""

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Dict, Any, Optional

from ml_model import AttackClassifier


class RealTimeDetector:
    def __init__(self, log_path: str = "/home/honeypot/honeypot/var/log/cowrie/cowrie.json",
                 db_path: str = "cowrie_logs.db", print_debug: bool = False):
        self.log_path = log_path
        self.db_path = db_path
        self.classifier = AttackClassifier()   # uses your ml_model.AttackClassifier
        self.print_debug = print_debug

        # Ensure DB table to store classified events
        self._init_db()

    def _init_db(self):
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS classified_attacks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    src_ip TEXT,
                    src_port INTEGER,
                    dst_ip TEXT,
                    dst_port INTEGER,
                    eventid TEXT,
                    attack_type TEXT,
                    confidence REAL,
                    raw_log TEXT,
                    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"❌ DB init error: {e}")

    def _map_cowrie_to_features(self, log_entry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Map a Cowrie JSON event to the feature dictionary expected by the model.
        Update this mapping to match the features you used when building ml_dataset.csv.
        """
        # Defensive defaults
        return {
            "timestamp": log_entry.get("timestamp"),
            "eventid": log_entry.get("eventid", ""),
            "src_ip": log_entry.get("src_ip", ""),
            "src_port": log_entry.get("src_port") or 0,
            "dst_ip": log_entry.get("dst_ip", ""),
            "dst_port": log_entry.get("dst_port") or 0,
            "session": log_entry.get("session", ""),
            "username": log_entry.get("username", ""),
            "password": log_entry.get("password", ""),
            "input": log_entry.get("input", ""),
            "command": log_entry.get("command", ""),
            "protocol": log_entry.get("protocol", ""),
            "message": log_entry.get("message", ""),
            # numeric extras
            "message_length": len(str(log_entry.get("message", ""))),
            "duration": float(log_entry.get("duration", 0)) if "duration" in log_entry else 0.0
        }

    def _save_classification(self, log_entry: Dict[str, Any], prediction: Dict[str, Any]):
        """Insert classification into classified_attacks table."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO classified_attacks
                (timestamp, src_ip, src_port, dst_ip, dst_port, eventid, attack_type, confidence, raw_log)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                log_entry.get("timestamp"),
                log_entry.get("src_ip"),
                log_entry.get("src_port"),
                log_entry.get("dst_ip"),
                log_entry.get("dst_port"),
                log_entry.get("eventid"),
                prediction.get("attack_type"),
                float(prediction.get("confidence") or 0.0),
                json.dumps(log_entry, default=str)
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"❌ Error saving classification: {e}")

    def _process_line(self, line: str):
        """Parse a log line (JSON), map features, call classifier, handle result."""
        line = line.strip()
        if not line:
            return

        try:
            log_entry = json.loads(line)
        except json.JSONDecodeError:
            if self.print_debug:
                print("⚠️ Skipping invalid JSON line")
            return

        if self.print_debug:
            print("📝 New log event:", log_entry)

        # Map to features expected by model
        features = self._map_cowrie_to_features(log_entry)

        # Use classifier to predict. Most versions of your AttackClassifier accept a dict
        # (it calls prepare_features internally). We'll call predict_attack_type(dict).
        try:
            prediction = self.classifier.predict_attack_type(features)
        except Exception as e:
            # If classifier can't handle input, show debug info
            print(f"❌ Classification error: {e}")
            return

        if not prediction:
            if self.print_debug:
                print("⚠️ No prediction returned")
            return

        # Save result to DB and print alert if confidence high
        try:
            self._save_classification(log_entry, prediction)
        except Exception as e:
            print(f"❌ Saving classification failed: {e}")

        try:
            conf = float(prediction.get("confidence") or 0.0)
        except Exception:
            conf = 0.0

        if conf >= 0.7:
            print(f"🚨 ALERT: {prediction.get('attack_type')} from {log_entry.get('src_ip','unknown')} (confidence={conf:.3f})")
        else:
            if self.print_debug:
                print(f"ℹ️ Classified: {prediction.get('attack_type')} (confidence={conf:.3f})")

    def run_interactive(self, poll_interval: float = 1.0):
        """
        Tail the Cowrie JSON log and process new lines.
        This is the method your main.py expects; it blocks until Ctrl+C.
        """
        print("🔄 Starting interactive real-time detection...")
        print(f"📡 Tailing log: {self.log_path}")
        print("Press Ctrl+C to stop")

        # Try to ensure classifier has model loaded
        try:
            loaded = self.classifier.load_model()
            if not loaded:
                # If model not found, attempt to train/load dataset automatically
                print("⚠️ Model not found on disk. Attempting to train a model (using existing ml_dataset.csv)...")
                try:
                    train_result = self.classifier.train_model()
                    if train_result:
                        print("✅ Model trained and saved.")
                    else:
                        print("❌ Training failed or no dataset available.")
                except Exception as e:
                    print(f"❌ Training attempt failed: {e}")
        except Exception:
            # Some classifier implementations may not implement load_model; ignore
            pass

        # Open the log file and tail
        log_file = Path(self.log_path)
        if not log_file.exists():
            print(f"⚠️ Log file does not exist: {self.log_path}")
            return

        try:
            with open(self.log_path, "r", encoding="utf-8", errors="ignore") as fh:
                # Seek to the end (we only want new entries)
                fh.seek(0, os.SEEK_END)

                while True:
                    line = fh.readline()
                    if not line:
                        time.sleep(poll_interval)
                        continue
                    # Process the line (safe)
                    self._process_line(line)

        except KeyboardInterrupt:
            print("\n⏹️ Real-time detection stopped by user")
        except Exception as e:
            print(f"❌ Error in run_interactive: {e}")


if __name__ == "__main__":
    # Standalone debug run (prints incoming events)
    detector = RealTimeDetector(print_debug=True)
    detector.run_interactive()
