#!/usr/bin/env python3
"""
Fixed Dataset Builder for Cowrie SSH Honeypot Logs
Properly labels ALL attack types, not just brute force
"""

import pandas as pd
import numpy as np
import sqlite3
import logging
import re
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, List, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class CowrieDatasetBuilder:
    def __init__(self, db_path: str = "cowrie_logs.db"):
        self.db_path = db_path
        self.encoders: Dict[str, LabelEncoder] = {}

        # Comprehensive attack type patterns
        self.attack_patterns = {
            "brute_force": {
                "events": ["cowrie.login.failed"],
                "thresholds": {"failed_attempts": 3},
            },
            "reconnaissance": {
                "patterns": ["ls", "ps", "uname", "whoami", "ifconfig", "netstat", "pwd", "cat /etc/passwd"],
                "events": ["cowrie.command.input"]
            },
            "malware_injection": {
                "patterns": ["wget http", "curl http", "chmod +x", "/tmp/", "> /tmp/", "| bash", "&& bash"],
                "events": ["cowrie.command.input", "cowrie.session.file_download"]
            },
            "privilege_escalation": {
                "patterns": ["sudo", "su ", "passwd", "useradd", "usermod", "visudo", "chown root"],
                "events": ["cowrie.command.input"]
            },
        }

    def load_data(self) -> pd.DataFrame:
        """Load data from database or CSV."""
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query("SELECT * FROM cowrie_logs", conn)
            conn.close()
            if df.empty:
                logger.warning("No data found in database, falling back to CSV")
                df = pd.read_csv("cowrie_dataset.csv")
            logger.info(f"Loaded {len(df)} records")
            return df
        except Exception as e:
            logger.warning(f"Database load failed: {e}")
            try:
                df = pd.read_csv("cowrie_dataset.csv")
                logger.info(f"Loaded {len(df)} records from CSV")
                return df
            except Exception as e2:
                logger.error(f"CSV load failed: {e2}")
                return pd.DataFrame()

    def label_attacks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Properly label ALL attack types based on patterns and events."""
        if df.empty:
            return df
            
        df_labeled = df.copy()
        
        # Initialize all as normal
        df_labeled["attack_type"] = "normal"
        
        # Ensure string types for pattern matching
        df_labeled["eventid"] = df_labeled["eventid"].fillna("").astype(str)
        df_labeled["input"] = df_labeled["input"].fillna("").astype(str)
        df_labeled["command"] = df_labeled["command"].fillna("").astype(str)
        
        print("🔍 Starting attack labeling process...")
        
        # 1. Label brute force attacks (multiple failed logins from same IP)
        print("📊 Labeling brute force attacks...")
        failed_logins = df_labeled[df_labeled["eventid"] == "cowrie.login.failed"]
        if not failed_logins.empty:
            brute_force_ips = failed_logins.groupby("src_ip").size()
            brute_force_ips = brute_force_ips[brute_force_ips >= 3].index
            brute_mask = (df_labeled["src_ip"].isin(brute_force_ips)) & (df_labeled["eventid"] == "cowrie.login.failed")
            df_labeled.loc[brute_mask, "attack_type"] = "brute_force"
            print(f"   ✅ Brute force: {brute_mask.sum()} events")

        # 2. Label reconnaissance attacks
        print("📊 Labeling reconnaissance attacks...")
        recon_events = self.attack_patterns["reconnaissance"]["events"]
        recon_mask = df_labeled["eventid"].isin(recon_events)
        
        for pattern in self.attack_patterns["reconnaissance"]["patterns"]:
            pattern_mask = df_labeled["input"].str.contains(pattern, case=False, na=False) | df_labeled["command"].str.contains(pattern, case=False, na=False)
            df_labeled.loc[recon_mask & pattern_mask, "attack_type"] = "reconnaissance"
        
        recon_count = (df_labeled["attack_type"] == "reconnaissance").sum()
        print(f"   ✅ Reconnaissance: {recon_count} events")

        # 3. Label malware injection attacks
        print("📊 Labeling malware injection attacks...")
        malware_events = self.attack_patterns["malware_injection"]["events"]
        malware_mask = df_labeled["eventid"].isin(malware_events)
        
        for pattern in self.attack_patterns["malware_injection"]["patterns"]:
            pattern_mask = df_labeled["input"].str.contains(pattern, case=False, na=False) | df_labeled["command"].str.contains(pattern, case=False, na=False)
            df_labeled.loc[malware_mask & pattern_mask, "attack_type"] = "malware_injection"
        
        malware_count = (df_labeled["attack_type"] == "malware_injection").sum()
        print(f"   ✅ Malware injection: {malware_count} events")

        # 4. Label privilege escalation attacks
        print("📊 Labeling privilege escalation attacks...")
        priv_events = self.attack_patterns["privilege_escalation"]["events"]
        priv_mask = df_labeled["eventid"].isin(priv_events)
        
        for pattern in self.attack_patterns["privilege_escalation"]["patterns"]:
            pattern_mask = df_labeled["input"].str.contains(pattern, case=False, na=False) | df_labeled["command"].str.contains(pattern, case=False, na=False)
            df_labeled.loc[priv_mask & pattern_mask, "attack_type"] = "privilege_escalation"
        
        priv_count = (df_labeled["attack_type"] == "privilege_escalation").sum()
        print(f"   ✅ Privilege escalation: {priv_count} events")

        # Final statistics
        attack_counts = df_labeled["attack_type"].value_counts()
        print(f"🎯 Final attack distribution: {attack_counts.to_dict()}")
        
        return df_labeled

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features from raw data."""
        if df.empty:
            return df
            
        df_features = df.copy()

        # Process timestamp → numerical features
        if "timestamp" in df_features.columns:
            df_features["timestamp"] = pd.to_datetime(df_features["timestamp"], errors="coerce")
            df_features["hour"] = df_features["timestamp"].dt.hour.fillna(12).astype(int)
            df_features["day_of_week"] = df_features["timestamp"].dt.dayofweek.fillna(0).astype(int)
            df_features["is_weekend"] = df_features["day_of_week"].isin([5, 6]).astype(int)

        # Create numeric features from text fields
        df_features["input_length"] = df_features["input"].fillna("").astype(str).apply(len)
        df_features["message_length"] = df_features["message"].fillna("").astype(str).apply(len)
        
        # Encode categorical fields
        for cat_col in ["src_ip", "username", "eventid"]:
            if cat_col in df_features.columns:
                df_features[f"{cat_col}_encoded"] = self._encode_categorical(
                    df_features[cat_col].fillna("unknown").astype(str), cat_col
                )

        # Select only numeric columns for ML (keep attack_type)
        numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
        if 'attack_type' not in df_features.columns:
            logger.error("No attack_type column found!")
            return pd.DataFrame()
            
        df_features = df_features[numeric_cols + ['attack_type']]

        return df_features

    def _encode_categorical(self, series: pd.Series, column_name: str) -> pd.Series:
        """Encode categorical variables."""
        if column_name not in self.encoders:
            self.encoders[column_name] = LabelEncoder()
        try:
            encoded = self.encoders[column_name].fit_transform(series)
            return pd.Series(encoded, index=series.index)
        except Exception as e:
            logger.error(f"Error encoding {column_name}: {e}")
            return pd.Series([0] * len(series), index=series.index)

    def build_dataset(self, output_csv: str = "ml_dataset.csv") -> Tuple[pd.DataFrame, List[str]]:
        """Build the ML dataset with proper attack labeling."""
        df = self.load_data()
        if df.empty:
            logger.error("No data available to build dataset")
            return pd.DataFrame(), []

        print("🔄 Labeling attacks in the dataset...")
        # Label attacks
        df_labeled = self.label_attacks(df)
        
        # Extract features
        df_features = self.extract_features(df_labeled)

        # Ensure we have the target column
        if 'attack_type' not in df_features.columns:
            logger.error("No attack_type column after feature extraction")
            return pd.DataFrame(), []

        # Remove any rows with invalid attack types
        valid_attacks = ['normal', 'brute_force', 'reconnaissance', 'malware_injection', 'privilege_escalation']
        df_features = df_features[df_features['attack_type'].isin(valid_attacks)]

        if df_features.empty:
            logger.error("No valid attack types after filtering")
            return pd.DataFrame(), []

        # Select features (all numeric columns except target)
        feature_cols = [col for col in df_features.columns if col != 'attack_type']
        
        try:
            df_features.to_csv(output_csv, index=False)
            logger.info(f"✅ ML dataset saved to {output_csv}")
            logger.info(f"📊 Final dataset shape: {df_features.shape}")
            
            # Show detailed attack distribution
            attack_dist = df_features['attack_type'].value_counts()
            logger.info("🎯 Final Attack Distribution:")
            for attack_type, count in attack_dist.items():
                percentage = (count / len(df_features)) * 100
                logger.info(f"   {attack_type}: {count} ({percentage:.1f}%)")
            
            return df_features, feature_cols
        except Exception as e:
            logger.error(f"Failed to save dataset: {e}")
            return pd.DataFrame(), []

def main():
    builder = CowrieDatasetBuilder()
    dataset, features = builder.build_dataset()
    if not dataset.empty:
        print(f"✅ Dataset built successfully! Shape: {dataset.shape}")
        print(f"📊 Features: {len(features)}")
        print(f"🎯 Attack types distribution:")
        print(dataset['attack_type'].value_counts())
    else:
        print("❌ Failed to build dataset")

if __name__ == "__main__":
    main()
