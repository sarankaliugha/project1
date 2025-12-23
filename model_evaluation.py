#!/usr/bin/env python3
"""
Random Forest Model Training & Evaluation for Honeypot Attack Detection
Shows detailed training and testing accuracy metrics
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                           precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import time

class ModelEvaluator:
    def __init__(self):
        self.model = None
        self.feature_columns = []
        self.label_encoder = LabelEncoder()
        self.results = {}
        
    def load_datasets(self, training_path='training_dataset.csv', testing_path='testing_dataset.csv'):
        """Load training and testing datasets."""
        print("📁 Loading datasets...")
        
        try:
            # Load training data
            self.train_df = pd.read_csv(training_path)
            print(f"✅ Training data loaded: {self.train_df.shape}")
            
            # Load testing data  
            self.test_df = pd.read_csv(testing_path)
            print(f"✅ Testing data loaded: {self.test_df.shape}")
            
            # Check for required columns
            if 'attack_type' not in self.train_df.columns or 'attack_type' not in self.test_df.columns:
                raise ValueError("❌ 'attack_type' column not found in datasets")
                
            return True
            
        except FileNotFoundError as e:
            print(f"❌ Dataset file not found: {e}")
            return False
        except Exception as e:
            print(f"❌ Error loading datasets: {e}")
            return False
    
    def prepare_features(self):
        """Prepare features for training and testing."""
        print("\n🔧 Preparing features...")
        
        # Select numeric features (exclude target and non-numeric columns)
        self.feature_columns = [col for col in self.train_df.columns 
                              if col != 'attack_type' and self.train_df[col].dtype in [np.number]]
        
        print(f"📊 Using {len(self.feature_columns)} features: {self.feature_columns}")
        
        # Prepare training features and target
        self.X_train = self.train_df[self.feature_columns].fillna(0)
        self.y_train = self.train_df['attack_type']
        
        # Prepare testing features and target
        self.X_test = self.test_df[self.feature_columns].fillna(0)
        self.y_test = self.test_df['attack_type']
        
        # Encode target labels
        self.y_train_encoded = self.label_encoder.fit_transform(self.y_train)
        self.y_test_encoded = self.label_encoder.transform(self.y_test)
        
        print(f"🎯 Classes: {self.label_encoder.classes_}")
        print(f"📈 Training set: {self.X_train.shape}")
        print(f"📊 Testing set: {self.X_test.shape}")
    
    def train_random_forest(self):
        """Train Random Forest classifier with hyperparameter tuning."""
        print("\n🤖 Training Random Forest Model...")
        print("⏳ This may take a few minutes...")
        
        start_time = time.time()
        
        # Define parameter grid for hyperparameter tuning
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['sqrt', 'log2']
        }
        
        # Create Random Forest classifier
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        # Perform grid search with cross-validation
        print("🔍 Performing hyperparameter tuning...")
        grid_search = GridSearchCV(
            rf, param_grid, cv=5, scoring='accuracy', 
            n_jobs=-1, verbose=1, return_train_score=True
        )
        
        grid_search.fit(self.X_train, self.y_train_encoded)
        
        # Get best model
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        training_time = time.time() - start_time
        
        print(f"✅ Training completed in {training_time:.2f} seconds")
        print(f"🎯 Best parameters: {self.best_params}")
        
        return training_time
    
    def evaluate_model(self):
        """Comprehensive model evaluation."""
        print("\n📊 Evaluating Model Performance...")
        
        # Training predictions
        y_train_pred = self.model.predict(self.X_train)
        y_train_pred_proba = self.model.predict_proba(self.X_train)
        
        # Testing predictions
        y_test_pred = self.model.predict(self.X_test)
        y_test_pred_proba = self.model.predict_proba(self.X_test)
        
        # Calculate metrics
        train_accuracy = accuracy_score(self.y_train_encoded, y_train_pred)
        test_accuracy = accuracy_score(self.y_test_encoded, y_test_pred)
        
        train_precision = precision_score(self.y_train_encoded, y_train_pred, average='weighted')
        test_precision = precision_score(self.y_test_encoded, y_test_pred, average='weighted')
        
        train_recall = recall_score(self.y_train_encoded, y_train_pred, average='weighted')
        test_recall = recall_score(self.y_test_encoded, y_test_pred, average='weighted')
        
        train_f1 = f1_score(self.y_train_encoded, y_train_pred, average='weighted')
        test_f1 = f1_score(self.y_test_encoded, y_test_pred, average='weighted')
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train_encoded, cv=5)
        
        # Store results
        self.results = {
            'training_accuracy': train_accuracy,
            'testing_accuracy': test_accuracy,
            'training_precision': train_precision,
            'testing_precision': test_precision,
            'training_recall': train_recall,
            'testing_recall': test_recall,
            'training_f1': train_f1,
            'testing_f1': test_f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores,
            'feature_importance': self.get_feature_importance(),
            'confusion_matrix': confusion_matrix(self.y_test_encoded, y_test_pred),
            'classification_report': classification_report(self.y_test_encoded, y_test_pred, 
                                                         target_names=self.label_encoder.classes_),
            'y_true': self.y_test_encoded,
            'y_pred': y_test_pred,
            'y_true_labels': self.y_test,
            'y_pred_labels': self.label_encoder.inverse_transform(y_test_pred)
        }
        
        return self.results
    
    def get_feature_importance(self):
        """Get feature importance scores."""
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def print_detailed_metrics(self):
        """Print comprehensive performance metrics."""
        results = self.results
        
        print("\n" + "="*70)
        print("🎯 RANDOM FOREST MODEL PERFORMANCE METRICS")
        print("="*70)
        
        # Accuracy Comparison
        print(f"\n📊 ACCURACY SCORES:")
        print(f"   Training Accuracy:   {results['training_accuracy']:.4f} ({results['training_accuracy']*100:.2f}%)")
        print(f"   Testing Accuracy:    {results['testing_accuracy']:.4f} ({results['testing_accuracy']*100:.2f}%)")
        print(f"   Cross-Validation:    {results['cv_mean']:.4f} ± {results['cv_std']:.4f}")
        
        # Other Metrics
        print(f"\n📈 DETAILED METRICS:")
        print(f"   Training Precision:  {results['training_precision']:.4f}")
        print(f"   Testing Precision:   {results['testing_precision']:.4f}")
        print(f"   Training Recall:     {results['training_recall']:.4f}")
        print(f"   Testing Recall:      {results['testing_recall']:.4f}")
        print(f"   Training F1-Score:   {results['training_f1']:.4f}")
        print(f"   Testing F1-Score:    {results['testing_f1']:.4f}")
        
        # Cross-validation scores
        print(f"\n🔄 CROSS-VALIDATION SCORES (5-fold):")
        for i, score in enumerate(results['cv_scores'], 1):
            print(f"   Fold {i}: {score:.4f}")
        
        # Classification Report
        print(f"\n📋 CLASSIFICATION REPORT:")
        print(results['classification_report'])
        
        # Feature Importance
        print(f"\n🔍 TOP 10 FEATURE IMPORTANCES:")
        print(results['feature_importance'].head(10).to_string(index=False))
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix."""
        plt.figure(figsize=(10, 8))
        cm = self.results['confusion_matrix']
        classes = self.label_encoder.classes_
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes)
        plt.title('Confusion Matrix - Random Forest Classifier')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, top_n=15):
        """Plot feature importance."""
        importance_df = self.results['feature_importance'].head(top_n)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Most Important Features - Random Forest')
        plt.xlabel('Feature Importance Score')
        plt.tight_layout()
        plt.show()
    
    def plot_accuracy_comparison(self):
        """Plot training vs testing accuracy comparison."""
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        training_scores = [
            self.results['training_accuracy'],
            self.results['training_precision'], 
            self.results['training_recall'],
            self.results['training_f1']
        ]
        testing_scores = [
            self.results['testing_accuracy'],
            self.results['testing_precision'],
            self.results['testing_recall'], 
            self.results['testing_f1']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.figure(figsize=(12, 6))
        plt.bar(x - width/2, training_scores, width, label='Training', alpha=0.8)
        plt.bar(x + width/2, testing_scores, width, label='Testing', alpha=0.8)
        
        plt.xlabel('Metrics')
        plt.ylabel('Scores')
        plt.title('Training vs Testing Performance Comparison')
        plt.xticks(x, metrics)
        plt.legend()
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for i, v in enumerate(training_scores):
            plt.text(i - width/2, v + 0.01, f'{v:.3f}', ha='center')
        for i, v in enumerate(testing_scores):
            plt.text(i + width/2, v + 0.01, f'{v:.3f}', ha='center')
            
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filename='random_forest_model.pkl'):
        """Save trained model and metadata."""
        model_data = {
            'model': self.model,
            'feature_columns': self.feature_columns,
            'label_encoder': self.label_encoder,
            'results': self.results,
            'best_params': self.best_params
        }
        
        joblib.dump(model_data, filename)
        print(f"💾 Model saved as: {filename}")
    
    def run_complete_evaluation(self):
        """Run complete model training and evaluation pipeline."""
        print("🚀 Starting Complete Model Evaluation Pipeline")
        print("="*70)
        
        # Load datasets
        if not self.load_datasets():
            return
        
        # Prepare features
        self.prepare_features()
        
        # Train model
        training_time = self.train_random_forest()
        
        # Evaluate model
        self.evaluate_model()
        
        # Print results
        self.print_detailed_metrics()
        
        # Generate plots
        print("\n📊 Generating visualizations...")
        self.plot_accuracy_comparison()
        self.plot_confusion_matrix()
        self.plot_feature_importance()
        
        # Save model
        self.save_model()
        
        print(f"\n✅ Evaluation completed in {training_time:.2f} seconds")
        
        return self.results

def main():
    """Main function to run model evaluation."""
    evaluator = ModelEvaluator()
    results = evaluator.run_complete_evaluation()
    
    if results:
        print("\n🎉 MODEL EVALUATION SUMMARY:")
        print(f"   Final Testing Accuracy: {results['testing_accuracy']:.4f} ({results['testing_accuracy']*100:.2f}%)")
        print(f"   Model is ready for deployment!")
        
        # Show some predictions
        print(f"\n🔮 SAMPLE PREDICTIONS:")
        sample_indices = np.random.choice(len(results['y_true_labels']), 10, replace=False)
        for idx in sample_indices:
            true_label = results['y_true_labels'].iloc[idx]
            pred_label = results['y_pred_labels'][idx]
            status = "✅" if true_label == pred_label else "❌"
            print(f"   {status} True: {true_label:.<20} Predicted: {pred_label}")

if __name__ == "__main__":
    main()
