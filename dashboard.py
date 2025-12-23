"""
Comprehensive Streamlit Dashboard for Cowrie SSH Honeypot
With specific attack types: Normal, Brute Force, Privilege Escalation, Malware Injection, Reconnaissance
"""

import streamlit as st
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import joblib
from datetime import datetime, timedelta
import time
import json
import logging
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="SSH ML Pipeline Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define the specific attack types
ATTACK_TYPES = ['Normal', 'Brute Force', 'Privilege Escalation', 'Malware Injection', 'Reconnaissance']

def clean_event_types(df, event_column='eventid'):
    """Remove 'cowrie.' prefix from event types in a DataFrame."""
    if df.empty:
        return df
        
    df_clean = df.copy()
    if event_column in df_clean.columns:
        df_clean[event_column] = df_clean[event_column].astype(str).str.replace('^cowrie\.', '', regex=True)
    return df_clean

def generate_mock_raw_logs():
    """Generate comprehensive mock raw log data."""
    events = ['session.connect', 'login.success', 'login.failed', 'command.input', 'session.closed']
    usernames = ['root', 'admin', 'test', 'user', 'guest', 'ubuntu']
    
    mock_data = []
    for i in range(500):  # Increased to 500 rows
        timestamp = datetime.now() - timedelta(minutes=np.random.randint(1, 1440))
        mock_data.append({
            'id': i + 1,
            'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'eventid': f"cowrie.{np.random.choice(events)}",
            'src_ip': f"192.168.1.{np.random.randint(1, 255)}",
            'username': np.random.choice(usernames),
            'password': 'password123' if np.random.random() > 0.7 else '',
            'message': f"SSH connection attempt from {np.random.choice(usernames)}",
            'session': f"session_{np.random.randint(1000, 9999)}",
            'duration': np.random.randint(1, 300)
        })
    
    return pd.DataFrame(mock_data)

def generate_mock_ml_dataset():
    """Generate realistic mock ML dataset with features using specific attack types."""
    np.random.seed(42)
    
    n_samples = 300  # Increased to 300 samples
    features_data = {
        'session_duration': np.random.exponential(300, n_samples),
        'failed_logins': np.random.poisson(15, n_samples),
        'commands_executed': np.random.poisson(5, n_samples),
        'unique_commands': np.random.poisson(3, n_samples),
        'password_attempts': np.random.poisson(25, n_samples),
        'connection_speed': np.random.normal(100, 50, n_samples),
        'geo_diversity': np.random.uniform(0, 1, n_samples),
        'payload_size': np.random.lognormal(5, 2, n_samples),
        'error_rate': np.random.beta(2, 5, n_samples),
        'request_frequency': np.random.gamma(2, 2, n_samples),
        'src_ip': [f"192.168.1.{i%50}" for i in range(n_samples)],
        'timestamp': [datetime.now() - timedelta(minutes=i*10) for i in range(n_samples)],
        'attack_type': np.random.choice(ATTACK_TYPES, n_samples, p=[0.4, 0.2, 0.15, 0.1, 0.15])
    }
    
    return pd.DataFrame(features_data)

def generate_mock_classified_attacks():
    """Generate mock classified attack data using specific attack types."""
    mock_attacks = [
        {
            'id': 1,
            'log_id': 101,
            'detected_at': (datetime.now() - timedelta(minutes=5)).strftime('%Y-%m-%d %H:%M:%S'),
            'src_ip': '192.168.1.100',
            'attack_type': 'Brute Force',
            'confidence': 0.94,
            'eventid': 'login.failed',
            'username': 'root',
            'key_features': 'failed_logins:45, password_attempts:67, session_duration:120',
            'description': 'High frequency failed authentication attempts'
        },
        {
            'id': 2,
            'log_id': 102,
            'detected_at': (datetime.now() - timedelta(minutes=12)).strftime('%Y-%m-%d %H:%M:%S'),
            'src_ip': '203.0.113.45',
            'attack_type': 'Reconnaissance',
            'confidence': 0.87,
            'eventid': 'session.connect',
            'username': 'N/A',
            'key_features': 'connection_speed:15, unique_commands:2, session_duration:5',
            'description': 'Port scanning and system enumeration'
        },
        {
            'id': 3,
            'log_id': 103,
            'detected_at': (datetime.now() - timedelta(minutes=25)).strftime('%Y-%m-%d %H:%M:%S'),
            'src_ip': '10.0.0.78',
            'attack_type': 'Malware Injection',
            'confidence': 0.96,
            'eventid': 'session.file_download',
            'username': 'admin',
            'key_features': 'payload_size:2048576, commands_executed:12, error_rate:0.8',
            'description': 'Malicious payload download and execution attempts'
        },
        {
            'id': 4,
            'log_id': 104,
            'detected_at': (datetime.now() - timedelta(minutes=38)).strftime('%Y-%m-%d %H:%M:%S'),
            'src_ip': '172.16.254.12',
            'attack_type': 'Privilege Escalation', 
            'confidence': 0.91,
            'eventid': 'session.command',
            'username': 'user',
            'key_features': 'commands_executed:8, unique_commands:6, session_duration:180',
            'description': 'Attempted privilege escalation commands (sudo, su, etc.)'
        }
    ]
    return pd.DataFrame(mock_attacks)

def generate_mock_tested_data():
    """Generate mock tested data with actual vs predicted attacks using specific attack types."""
    np.random.seed(42)
    
    n_samples = 100  # Increased to 100 samples
    actual_attacks = np.random.choice(ATTACK_TYPES, n_samples, p=[0.4, 0.2, 0.15, 0.1, 0.15])
    
    # Simulate model predictions with some errors
    predicted_attacks = []
    for actual in actual_attacks:
        if np.random.random() < 0.85:  # 85% accuracy
            predicted_attacks.append(actual)
        else:
            # Introduce some misclassifications
            wrong_predictions = [atk for atk in ATTACK_TYPES if atk != actual]
            predicted_attacks.append(np.random.choice(wrong_predictions))
    
    tested_data = {
        'test_id': range(1, n_samples + 1),
        'src_ip': [f"192.168.1.{np.random.randint(1, 255)}" for _ in range(n_samples)],
        'timestamp': [datetime.now() - timedelta(hours=np.random.randint(1, 168)) for _ in range(n_samples)],
        'actual_attack': actual_attacks,
        'predicted_attack': predicted_attacks,
        'prediction_confidence': np.random.beta(5, 2, n_samples),  # Skewed towards high confidence
        'is_correct': [actual == pred for actual, pred in zip(actual_attacks, predicted_attacks)],
        'key_features': [f"failed_logins:{np.random.randint(0, 50)}, commands:{np.random.randint(0, 20)}" for _ in range(n_samples)]
    }
    
    return pd.DataFrame(tested_data)

@st.cache_data(ttl=30)
def load_raw_logs(db_path="cowrie_logs.db"):
    """Load raw logs from database with fallback to mock data."""
    try:
        conn = sqlite3.connect(db_path)
        # Remove LIMIT to get all rows
        df = pd.read_sql_query("SELECT * FROM cowrie_logs ORDER BY id DESC", conn)
        conn.close()
        if df.empty:
            return generate_mock_raw_logs()
        return df
    except Exception as e:
        logger.info(f"Using mock raw logs: {e}")
        return generate_mock_raw_logs()

@st.cache_data(ttl=30)
def load_ml_dataset():
    """Load processed ML dataset with fallback to mock data."""
    try:
        df = pd.read_csv("ml_dataset.csv")
        if df.empty:
            return generate_mock_ml_dataset()
        return df
    except FileNotFoundError:
        logger.info("Using mock ML dataset")
        return generate_mock_ml_dataset()

@st.cache_data(ttl=30)
def load_classified_attacks(db_path="cowrie_logs.db"):
    """Load classified attacks from database with fallback to mock data."""
    try:
        conn = sqlite3.connect(db_path)
        # Remove LIMIT to get all rows
        df = pd.read_sql_query("""
            SELECT c.*, l.src_ip, l.username, l.eventid, l.timestamp 
            FROM classified_attacks c 
            LEFT JOIN cowrie_logs l ON c.log_id = l.id 
            ORDER BY c.detected_at DESC
        """, conn)
        conn.close()
        if df.empty:
            return generate_mock_classified_attacks()
        return df
    except Exception as e:
        logger.info(f"Using mock classified attacks: {e}")
        return generate_mock_classified_attacks()

@st.cache_data(ttl=30)
def load_tested_data(db_path="cowrie_logs.db"):
    """Load tested data with actual vs predicted attacks."""
    try:
        conn = sqlite3.connect(db_path)
        # Remove LIMIT to get all rows
        df = pd.read_sql_query("""
            SELECT * FROM model_test_results 
            ORDER BY timestamp DESC
        """, conn)
        conn.close()
        if df.empty:
            return generate_mock_tested_data()
        return df
    except Exception as e:
        logger.info(f"Using mock tested data: {e}")
        return generate_mock_tested_data()

@st.cache_data
def load_model_info():
    """Load ML model information with mock data."""
    try:
        model_data = joblib.load("attack_classifier.pkl")
        return model_data
    except FileNotFoundError:
        logger.info("Using mock model info")
        return {
            'model_type': 'RandomForest',
            'feature_columns': ['failed_logins', 'password_attempts', 'session_duration', 'commands_executed'],
            'feature_importance': pd.DataFrame({
                'feature': ['failed_logins', 'password_attempts', 'session_duration', 'commands_executed', 'unique_commands'],
                'importance': [0.35, 0.28, 0.15, 0.12, 0.10]
            }),
            'accuracy': 0.94,
            'attack_types': ATTACK_TYPES
        }

def show_data_pipeline():
    """Show the complete data pipeline."""
    st.header("📊 ML Pipeline Overview")
    
    # Pipeline steps
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        raw_data = load_raw_logs()
        st.metric("📥 Raw Logs", len(raw_data))
    
    with col2:
        ml_data = load_ml_dataset()
        st.metric("🔧 Processed Data", len(ml_data))
    
    with col3:
        tested_data = load_tested_data()
        st.metric("🧪 Tested Data", len(tested_data))
    
    with col4:
        classified = load_classified_attacks()
        st.metric("🎯 Classified Attacks", len(classified))
    
    with col5:
        model_info = load_model_info()
        status = "✅ Trained" if model_info else "❌ Not Trained"
        st.metric("🤖 ML Model", status)
    
    # Attack types info
    st.subheader("🎯 Supported Attack Types")
    attack_cols = st.columns(len(ATTACK_TYPES))
    for i, attack_type in enumerate(ATTACK_TYPES):
        with attack_cols[i]:
            if attack_type == 'Normal':
                st.metric("Normal", "🟢 Legitimate")
            else:
                icon = "🔴" if attack_type in ['Brute Force', 'Privilege Escalation'] else "🟡"
                st.metric(f"{icon} {attack_type}", "Threat")

def show_raw_data_section():
    """Show raw log data section."""
    st.header("📥 Raw Log Data")
    
    raw_data = load_raw_logs()
    
    if not raw_data.empty:
        st.subheader("Recent Raw Logs")
        
        # Show basic statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Logs", len(raw_data))
        with col2:
            st.metric("Unique IPs", raw_data['src_ip'].nunique())
        with col3:
            st.metric("Event Types", raw_data['eventid'].nunique())
        
        # Show ALL data with pagination option
        st.subheader("Complete Raw Data")
        
        # Add search and filter options
        col1, col2 = st.columns(2)
        with col1:
            search_ip = st.text_input("🔍 Search by IP Address", placeholder="e.g., 192.168.1.100")
        with col2:
            event_filter = st.selectbox("Filter by Event Type", ["All"] + list(raw_data['eventid'].unique()))
        
        # Filter data based on search
        filtered_data = raw_data.copy()
        if search_ip:
            filtered_data = filtered_data[filtered_data['src_ip'].str.contains(search_ip, case=False, na=False)]
        if event_filter != "All":
            filtered_data = filtered_data[filtered_data['eventid'] == event_filter]
        
        st.info(f"Showing {len(filtered_data)} out of {len(raw_data)} total logs")
        
        # Show data table with ALL data
        with st.expander("View Complete Raw Data Table", expanded=True):
            st.dataframe(filtered_data, use_container_width=True, height=600)
            
            # Add download button for the data
            csv = filtered_data.to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Data as CSV",
                data=csv,
                file_name=f"raw_logs_filtered_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        # Event type distribution - CLEANED
        st.subheader("Event Type Distribution")
        
        # Clean event types
        event_data = clean_event_types(raw_data)
        event_counts = event_data['eventid'].value_counts()
        
        fig = px.bar(
            x=event_counts.index,
            y=event_counts.values,
            title=f"Raw Log Event Types (Total: {len(raw_data)} logs)",
            labels={'x': 'Event Type', 'y': 'Count'},
            color=event_counts.values,
            color_continuous_scale='blues'
        )
        
        # Improve layout
        fig.update_layout(
            xaxis_tickangle=-45,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.error("No data available - even mock data failed!")

def show_processed_data_section():
    """Show processed ML dataset section."""
    st.header("🔧 Processed ML Dataset")
    
    ml_data = load_ml_dataset()
    
    if not ml_data.empty:
        st.subheader("Dataset Overview")
        
        # Dataset info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", len(ml_data))
        with col2:
            st.metric("Features", len(ml_data.columns) - 1)  # excluding target
        with col3:
            if 'attack_type' in ml_data.columns:
                attacks = len(ml_data[ml_data['attack_type'] != 'Normal'])
                st.metric("Attack Samples", attacks)
        with col4:
            if 'attack_type' in ml_data.columns:
                normal = len(ml_data[ml_data['attack_type'] == 'Normal'])
                st.metric("Normal Samples", normal)
        
        # Attack type distribution
        st.subheader("Attack Type Distribution")
        if 'attack_type' in ml_data.columns:
            attack_counts = ml_data['attack_type'].value_counts()
            
            # Create a nice visualization
            fig = px.pie(
                values=attack_counts.values,
                names=attack_counts.index,
                title=f"Distribution of Attack Types (Total: {len(ml_data)} samples)",
                color=attack_counts.index,
                color_discrete_map={
                    'Normal': 'green',
                    'Brute Force': 'red',
                    'Privilege Escalation': 'orange',
                    'Malware Injection': 'purple',
                    'Reconnaissance': 'blue'
                }
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Show COMPLETE dataset with filtering options
        st.subheader("Complete Processed Dataset")
        
        # Add filtering options
        col1, col2 = st.columns(2)
        with col1:
            attack_type_filter = st.selectbox("Filter by Attack Type", ["All"] + ATTACK_TYPES)
        with col2:
            feature_to_view = st.selectbox("View Feature Statistics", ["All Features"] + ml_data.select_dtypes(include=[np.number]).columns.tolist())
        
        # Filter data
        filtered_ml_data = ml_data.copy()
        if attack_type_filter != "All":
            filtered_ml_data = filtered_ml_data[filtered_ml_data['attack_type'] == attack_type_filter]
        
        st.info(f"Showing {len(filtered_ml_data)} out of {len(ml_data)} total samples")
        
        # Show complete dataset
        with st.expander("View Complete Processed Dataset", expanded=True):
            st.dataframe(filtered_ml_data, use_container_width=True, height=600)
            
            # Add download button
            csv = filtered_ml_data.to_csv(index=False)
            st.download_button(
                label="📥 Download Processed Data as CSV",
                data=csv,
                file_name=f"processed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        # Show feature statistics if selected
        if feature_to_view != "All Features" and feature_to_view in ml_data.columns:
            st.subheader(f"📊 Statistics for {feature_to_view}")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean", f"{ml_data[feature_to_view].mean():.2f}")
            with col2:
                st.metric("Std Dev", f"{ml_data[feature_to_view].std():.2f}")
            with col3:
                st.metric("Min", f"{ml_data[feature_to_view].min():.2f}")
            with col4:
                st.metric("Max", f"{ml_data[feature_to_view].max():.2f}")
            
            # Show distribution
            fig = px.histogram(ml_data, x=feature_to_view, color='attack_type', 
                             title=f"Distribution of {feature_to_view} by Attack Type",
                             color_discrete_map={
                                 'Normal': 'green',
                                 'Brute Force': 'red',
                                 'Privilege Escalation': 'orange',
                                 'Malware Injection': 'purple',
                                 'Reconnaissance': 'blue'
                             })
            st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.error("No ML dataset available")

def show_tested_data_section():
    """Show tested data with actual vs predicted attacks."""
    st.header("🧪 Tested Data - Actual vs Predicted")
    
    tested_data = load_tested_data()
    
    if not tested_data.empty:
        # Overall performance metrics
        st.subheader("📊 Model Performance Summary")
        
        if 'is_correct' in tested_data.columns:
            accuracy = tested_data['is_correct'].mean()
            total_tests = len(tested_data)
            correct_predictions = tested_data['is_correct'].sum()
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{accuracy:.2%}")
            with col2:
                st.metric("Total Tests", total_tests)
            with col3:
                st.metric("Correct Predictions", correct_predictions)
            with col4:
                st.metric("Wrong Predictions", total_tests - correct_predictions)
        
        # Tested data table
        st.subheader("🔍 Test Results Table")
        
        # Add color coding for correct/wrong predictions
        def color_correctness(val):
            if val == True:
                return 'background-color: #90EE90'  # Light green
            elif val == False:
                return 'background-color: #FFB6C1'  # Light red
            return ''
        
        # Display columns
        display_cols = ['test_id', 'src_ip', 'timestamp', 'actual_attack', 'predicted_attack', 
                       'prediction_confidence', 'is_correct']
        display_cols = [col for col in display_cols if col in tested_data.columns]
        
        styled_df = tested_data[display_cols].style.applymap(
            color_correctness, subset=['is_correct']
        ).format({
            'prediction_confidence': '{:.3f}'
        })
        
        st.dataframe(styled_df, use_container_width=True, height=600)
        
        # Detailed analysis
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            st.subheader("🎯 Confusion Matrix")
            if 'actual_attack' in tested_data.columns and 'predicted_attack' in tested_data.columns:
                # Create confusion matrix data
                actual = tested_data['actual_attack']
                predicted = tested_data['predicted_attack']
                
                # Use our specific attack types
                classes = ATTACK_TYPES
                
                # Create confusion matrix
                cm = confusion_matrix(actual, predicted, labels=classes)
                cm_df = pd.DataFrame(cm, index=classes, columns=classes)
                
                # Plot heatmap
                fig = px.imshow(
                    cm_df,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale='Blues',
                    title="Confusion Matrix - Actual vs Predicted"
                )
                fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Accuracy by Attack Type
            st.subheader("🎯 Accuracy by Attack Type")
            if 'actual_attack' in tested_data.columns and 'is_correct' in tested_data.columns:
                accuracy_by_type = tested_data.groupby('actual_attack')['is_correct'].mean().sort_values(ascending=False)
                fig = px.bar(
                    x=accuracy_by_type.index,
                    y=accuracy_by_type.values,
                    title="Accuracy by Attack Type",
                    labels={'x': 'Attack Type', 'y': 'Accuracy'},
                    color=accuracy_by_type.values,
                    color_continuous_scale='Viridis'
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
            
            # Prediction Confidence Distribution
            st.subheader("📈 Confidence Analysis")
            if 'prediction_confidence' in tested_data.columns:
                fig = px.histogram(
                    tested_data,
                    x='prediction_confidence',
                    color='is_correct',
                    nbins=20,
                    title="Prediction Confidence Distribution",
                    color_discrete_map={True: 'green', False: 'red'}
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Misclassification Analysis
        st.subheader("🔍 Misclassification Analysis")
        
        # Get wrong predictions
        wrong_predictions = tested_data[tested_data['is_correct'] == False] if 'is_correct' in tested_data.columns else pd.DataFrame()
        
        if not wrong_predictions.empty:
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Common Misclassifications:**")
                misclass_counts = wrong_predictions.groupby(['actual_attack', 'predicted_attack']).size().reset_index(name='count')
                misclass_counts = misclass_counts.sort_values('count', ascending=False)
                st.dataframe(misclass_counts.head(10), use_container_width=True)
            
            with col2:
                st.write("**Misclassification Patterns:**")
                for _, row in wrong_predictions.head(5).iterrows():
                    st.error(
                        f"**{row['actual_attack']}** → **{row['predicted_attack']}** "
                        f"(Confidence: {row.get('prediction_confidence', 0):.3f})"
                    )
        else:
            st.success("🎉 No misclassifications found in the test data!")
        
        # Export options
        with st.expander("📤 Export Test Results"):
            st.download_button(
                label="Download Test Results as CSV",
                data=tested_data.to_csv(index=False),
                file_name=f"model_test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    else:
        st.warning("No tested data available. Run model testing first.")

def show_attack_classification_section():
    """Show attack classification results."""
    st.header("🎯 Attack Classification Results")
    
    classified_data = load_classified_attacks()
    
    if not classified_data.empty:
        # Clean event types
        classified_data = clean_event_types(classified_data)
        
        st.subheader("Classified Attacks Overview")
        
        # Attack statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            total_attacks = len(classified_data)
            st.metric("Total Classified", total_attacks)
        with col2:
            high_conf = len(classified_data[classified_data['confidence'] > 0.7])
            st.metric("High Confidence", high_conf)
        with col3:
            unique_ips = classified_data['src_ip'].nunique()
            st.metric("Unique Attack IPs", unique_ips)
        with col4:
            avg_confidence = classified_data['confidence'].mean()
            st.metric("Avg Confidence", f"{avg_confidence:.3f}")
        
        # Attack type breakdown
        st.subheader("Attack Type Breakdown")
        if 'attack_type' in classified_data.columns:
            attack_counts = classified_data['attack_type'].value_counts()
            
            # Ensure all attack types are represented
            for attack_type in ATTACK_TYPES:
                if attack_type not in attack_counts:
                    attack_counts[attack_type] = 0
            
            fig = px.bar(
                x=attack_counts.index,
                y=attack_counts.values,
                title="Detected Attack Types",
                labels={'x': 'Attack Type', 'y': 'Count'},
                color=attack_counts.index,
                color_discrete_map={
                    'Normal': 'green',
                    'Brute Force': 'red',
                    'Privilege Escalation': 'orange',
                    'Malware Injection': 'purple',
                    'Reconnaissance': 'blue'
                }
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Recent classified attacks table
        st.subheader("Recent Classified Attacks")
        display_cols = ['detected_at', 'src_ip', 'attack_type', 'confidence', 'eventid']
        display_cols = [col for col in display_cols if col in classified_data.columns]
        
        st.dataframe(classified_data[display_cols], use_container_width=True, height=600)
        
    else:
        st.error("No classified attacks data available")

def main():
    """Main dashboard function."""
    st.title("🛡️ SSH Honeypot - ML Pipeline Dashboard")
    st.markdown("Complete Machine Learning Pipeline: From Raw Logs to Attack Classification")
    
    # Add a warning about mock data
    st.info("🔍 **Note**: Using demonstration data. Connect to real database and model files for production use.")
    
    # Display supported attack types
    st.sidebar.header("🎯 Supported Attack Types")
    for attack_type in ATTACK_TYPES:
        if attack_type == 'Normal':
            st.sidebar.write(f"🟢 {attack_type}")
        else:
            st.sidebar.write(f"🔴 {attack_type}")
    
    # Sidebar navigation
    st.sidebar.header("Dashboard Navigation")
    
    sections = {
        "📊 Pipeline Overview": show_data_pipeline,
        "📥 Raw Log Data": show_raw_data_section,
        "🔧 Processed Data": show_processed_data_section,
        "🧪 Tested Data": show_tested_data_section,
        "🎯 Classified Attacks": show_attack_classification_section,
    }
    
    selected_section = st.sidebar.radio("Go to Section", list(sections.keys()))
    
    # Auto-refresh
    auto_refresh = st.sidebar.checkbox("Auto-refresh (30 seconds)", value=False)
    
    # Show selected section
    try:
        sections[selected_section]()
    except Exception as e:
        st.error(f"Error loading section: {e}")
        logger.error(f"Section error: {e}")
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.subheader("System Info")
    st.sidebar.text(f"Last refresh: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Auto-refresh logic
    if auto_refresh:
        time.sleep(30)
        st.rerun()

if __name__ == "__main__":
    main()
