#!/usr/bin/env python3
"""
Fixed Random Forest Model Evaluation with Error Handling
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_validate_datasets():
    """Load and validate datasets with proper error handling."""
    print("📁 Loading and validating datasets...")
    
    try:
        # Load datasets
        train_df = pd.read_csv('training_dataset_fixed.csv')
        test_df = pd.read_csv('testing_dataset_fixed.csv')
        
        print(f"✅ Training data: {train_df.shape}")
        print(f"✅ Testing data:  {test_df.shape}")
        
        # Check column consistency
        if list(train_df.columns) != list(test_df.columns):
            print("❌ Column mismatch between training and testing datasets")
            return None, None
        
        # Check for target column
        if 'attack_type' not in train_df.columns or 'attack_type' not in test_df.columns:
            print("❌ 'attack_type' column missing")
            return None, None
            
        print(f"🎯 Attack types in training: {train_df['attack_type'].unique()}")
        print(f"🎯 Attack types in testing:  {test_df['attack_type'].unique()}")
        
        return train_df, test_df
        
    except Exception as e:
        print(f"❌ Error loading datasets: {e}")
        return None, None

def train_and_evaluate_rf(train_df, test_df):
    """Train Random Forest and evaluate performance."""
    print("\n🤖 Training Random Forest Model...")
    
    # Prepare features
    feature_cols = [col for col in train_df.columns if col != 'attack_type' and train_df[col].dtype in ['int64', 'float64']]
    
    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df['attack_type']
    X_test = test_df[feature_cols].fillna(0)
    y_test = test_df['attack_type']
    
    print(f"📊 Using {len(feature_cols)} features")
    print(f"📈 Training set: {X_train.shape}")
    print(f"📊 Testing set:  {X_test.shape}")
    
    # Encode labels
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    
    print(f"🎯 Encoded classes: {list(le.classes_)}")
    
    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    rf.fit(X_train, y_train_encoded)
    
    # Make predictions
    y_train_pred = rf.predict(X_train)
    y_test_pred = rf.predict(X_test)
    
    # Calculate accuracies
    train_accuracy = accuracy_score(y_train_encoded, y_train_pred)
    test_accuracy = accuracy_score(y_test_encoded, y_test_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(rf, X_train, y_train_encoded, cv=5, scoring='accuracy')
    
    return {
        'model': rf,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'cv_scores': cv_scores,
        'feature_importance': pd.DataFrame({
            'feature': feature_cols,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False),
        'confusion_matrix': confusion_matrix(y_test_encoded, y_test_pred),
        'classification_report': classification_report(y_test_encoded, y_test_pred, target_names=le.classes_),
        'label_encoder': le,
        'feature_columns': feature_cols
    }

def print_results(results):
    """Print comprehensive results."""
    print("\n" + "="*60)
    print("🎯 RANDOM FOREST PERFORMANCE RESULTS")
    print("="*60)
    
    print(f"\n📊 ACCURACY METRICS:")
    print(f"   Training Accuracy:  {results['train_accuracy']:.4f} ({results['train_accuracy']*100:.2f}%)")
    print(f"   Testing Accuracy:   {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
    print(f"   Cross-Validation:    {results['cv_mean']:.4f} ± {results['cv_std']:.4f}")
    
    print(f"\n🔄 CROSS-VALIDATION SCORES (5-fold):")
    for i, score in enumerate(results['cv_scores'], 1):
        print(f"   Fold {i}: {score:.4f}")
    
    print(f"\n📋 CLASSIFICATION REPORT:")
    print(results['classification_report'])
    
    print(f"\n🔍 TOP 10 FEATURE IMPORTANCES:")
    print(results['feature_importance'].head(10).to_string(index=False))

def plot_results(results):
    """Create visualization plots."""
    # Accuracy comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    accuracies = [results['train_accuracy'], results['test_accuracy']]
    labels = ['Training', 'Testing']
    colors = ['blue', 'orange']
    bars = plt.bar(labels, accuracies, color=colors, alpha=0.7)
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom')
    
    # Feature importance
    plt.subplot(1, 3, 2)
    top_features = results['feature_importance'].head(10)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.title('Top 10 Feature Importances')
    plt.xlabel('Importance Score')
    
    # Confusion matrix
    plt.subplot(1, 3, 3)
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    plt.tight_layout()
    plt.show()

def main():
    """Main execution function."""
    print("🚀 Fixed Random Forest Model Evaluation")
    print("="*50)
    
    # Load datasets
    train_df, test_df = load_and_validate_datasets()
    if train_df is None or test_df is None:
        print("❌ Failed to load datasets. Please generate them first.")
        return
    
    # Train and evaluate
    results = train_and_evaluate_rf(train_df, test_df)
    
    # Print results
    print_results(results)
    
    # Create plots
    print("\n📊 Generating visualizations...")
    plot_results(results)
    
    # Save model
    model_data = {
        'model': results['model'],
        'feature_columns': results['feature_columns'],
        'label_encoder': results['label_encoder'],
        'results': results
    }
    joblib.dump(model_data, 'rf_model_trained.pkl')
    print(f"\n💾 Model saved as: rf_model_trained.pkl")
    
    print(f"\n🎉 Evaluation completed successfully!")
    print(f"🏆 Final Testing Accuracy: {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")

if __name__ == "__main__":
    main()
