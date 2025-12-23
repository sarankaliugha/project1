#!/usr/bin/env python3
"""
Machine Learning Model for Cowrie SSH Honeypot Attack Classification
Trains and evaluates RandomForest classifier for attack type prediction.
"""

import pandas as pd
import numpy as np
import joblib
from typing import Dict, Any, Optional, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from dataset_builder import CowrieDatasetBuilder


class AttackClassifier:
    """Machine Learning model for attack classification."""

    def __init__(self, model_path: str = "attack_classifier.pkl"):
        self.model_path = model_path
        self.model = None
        self.selected_features = []
        self.encoders = {}
        self.feature_columns = []
        self.is_trained = False

    def load_dataset(self, dataset_path: str = "ml_dataset.csv") -> Tuple[pd.DataFrame, List[str]]:
        """Load preprocessed dataset."""
        try:
            df = pd.read_csv(dataset_path)
            print(f"Loaded dataset with shape: {df.shape}")

            # Get numeric feature columns (excluding target and IDs)
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_columns = [col for col in numeric_columns
                               if col not in ['attack_type', 'id'] and 'id' not in col.lower()]

            return df, feature_columns

        except FileNotFoundError:
            print("Dataset file not found, building new dataset...")
            builder = CowrieDatasetBuilder()
            return builder.build_dataset(dataset_path)
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return pd.DataFrame(), []

    def train_model(self, dataset_path: str = "ml_dataset.csv", test_size: float = 0.2) -> Optional[Dict[str, Any]]:
        """Train the attack classification model."""
        try:
            dataset = pd.read_csv(dataset_path)

            if dataset.empty:
                print("❌ No dataset found. Please build dataset first.")
                return None

            print(f"🔄 Training on {len(dataset)} samples")

            # Prepare features and target
            feature_cols = [col for col in dataset.columns if col != 'attack_type']
            X = dataset[feature_cols].fillna(0)
            y = dataset['attack_type'] if 'attack_type' in dataset.columns else dataset.get('label', [])

            if len(y) == 0:
                print("No target variable found")
                return {}

            # Encode categorical features
            for col in X.columns:
                if X[col].dtype == 'object':
                    if col not in self.encoders:
                        self.encoders[col] = LabelEncoder()
                        X[col] = self.encoders[col].fit_transform(X[col].astype(str))
                    else:
                        X[col] = self.encoders[col].transform(X[col].astype(str))

            # Encode target variable
            self.encoders['target'] = LabelEncoder()
            y_encoded = self.encoders['target'].fit_transform(y)

            # Store feature columns
            self.feature_columns = feature_cols

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
            )

            print(f"Training set size: {X_train.shape[0]}")
            print(f"Test set size: {X_test.shape[0]}")

            # Train Random Forest with hyperparameter tuning
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }

            rf = RandomForestClassifier(random_state=42)

            print("Performing hyperparameter tuning...")
            grid_search = GridSearchCV(
                rf, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)

            # Use best model
            self.model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")

            # Evaluate model
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            # Cross-validation score
            cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)

            # Classification report
            target_names = self.encoders['target'].classes_
            class_report = classification_report(y_test, y_pred, target_names=target_names)

            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)

            # Save model and metadata
            model_data = {
                'model': self.model,
                'feature_columns': feature_cols,
                'encoders': self.encoders,
                'feature_importance': feature_importance,
                'is_trained': True
            }

            joblib.dump(model_data, self.model_path)
            print(f"💾 Model saved to {self.model_path}")

            return {
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'classification_report': class_report,
                'feature_importance': feature_importance,
                'best_params': grid_search.best_params_
            }

        except Exception as e:
            print(f"❌ Error training model: {e}")
            return None

    def load_model(self):
        """Load trained model from disk."""
        try:
            data = joblib.load(self.model_path)
            self.model = data['model']
            self.feature_columns = data['feature_columns']
            self.encoders = data['encoders']
            self.is_trained = True
            print(f"✅ Model loaded from {self.model_path}")
        except FileNotFoundError:
            print("❌ Model file not found. Train the model first.")
        except Exception as e:
            print(f"❌ Error loading model: {e}")

    def prepare_features(self, log_entry: Dict[str, Any]) -> np.ndarray:
        """Convert log entry into feature vector."""
        feature_vector = []
        for col in self.feature_columns:
            feature_vector.append(log_entry.get(col, 0))
        return np.array(feature_vector).reshape(1, -1)

    def predict_attack_type(self, log_entry: Dict[str, Any]) -> Dict[str, Any]:
        """Predict the attack type for a given log entry."""
        if self.model is None:
            self.load_model()
        if self.model is None:
            return {"attack_type": "Unknown", "confidence": 0.0}

        X = self.prepare_features(log_entry)
        prediction = self.model.predict(X)[0]
        confidence = (
            self.model.predict_proba(X).max()
            if hasattr(self.model, "predict_proba")
            else 1.0
        )

        # Decode prediction
        if 'target' in self.encoders:
            prediction = self.encoders['target'].inverse_transform([prediction])[0]

        return {
            "attack_type": prediction,
            "confidence": float(confidence)
        }

    def predict_batch(self, logs: pd.DataFrame) -> List[Dict[str, Any]]:
        """Predict attack types for a batch of log entries."""
        if self.model is None:
            self.load_model()
        if self.model is None:
            return []

        X = logs[self.feature_columns].fillna(0).to_numpy()
        preds = self.model.predict(X)

        results = []
        for i, pred in enumerate(preds):
            if 'target' in self.encoders:
                pred = self.encoders['target'].inverse_transform([pred])[0]
            confidence = (
                self.model.predict_proba([X[i]]).max()
                if hasattr(self.model, "predict_proba")
                else 1.0
            )
            results.append({
                "attack_type": pred,
                "confidence": float(confidence)
            })
        return results


def main():
    """Main function for testing the ML model."""
    classifier = AttackClassifier()

    # Train model
    results = classifier.train_model()

    if results:
        print("\nModel Training Results:")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Cross-validation: {results['cv_mean']:.4f} (+/- {results['cv_std'] * 2:.4f})")
        print(f"\nTop 10 Feature Importance:")
        print(results['feature_importance'].head(10).to_string())
    else:
        print("Model training failed")


if __name__ == "__main__":
    main()
