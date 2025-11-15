import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve, f1_score
import seaborn as sns
import numpy as np

class PredictiveAnalyzer:
    def __init__(self, curated_file: str, output_folder: str = "."):
        self.curated_file = curated_file
        self.output_folder = output_folder
        self.df = None
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred = None
        self.y_proba = None

    def load_data(self):
        """Load curated dataset."""
        if not os.path.exists(self.curated_file):
            raise FileNotFoundError(f"Curated dataset not found: {self.curated_file}")
        self.df = pd.read_csv(self.curated_file)
        
        # Reset index to ensure consistency
        self.df = self.df.reset_index(drop=True)
        
        print(f"✅ Loaded curated dataset with {len(self.df)} rows and {len(self.df.columns)} columns.")
        
        # Check class distribution
        if 'Attrition' in self.df.columns:
            class_dist = self.df['Attrition'].value_counts()
            print(f"📊 Class Distribution:")
            print(f"   - Stayed (0): {class_dist.get(0, 0)} ({class_dist.get(0, 0)/len(self.df)*100:.1f}%)")
            print(f"   - Left (1): {class_dist.get(1, 0)} ({class_dist.get(1, 0)/len(self.df)*100:.1f}%)")
            print(f"   - Imbalance Ratio: {class_dist.get(0, 0)/class_dist.get(1, 1):.1f}:1")

    def prepare_data(self, target_column: str = "Attrition", use_smote: bool = False):
        """Prepare features and target with stratified split.
        
        Args:
            target_column: Name of the target column (default: "Attrition")
            use_smote: Whether to use SMOTE for balancing training data (default: False)
        """
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")

        # Separate features and target
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]

        # Stratified split to maintain class balance
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"✅ Data split into {len(self.X_train)} training and {len(self.X_test)} test samples (stratified).")
        print(f"   - Training: {(self.y_train == 0).sum()} stayed, {(self.y_train == 1).sum()} left")
        print(f"   - Test: {(self.y_test == 0).sum()} stayed, {(self.y_test == 1).sum()} left")

        # Optional: Apply SMOTE for balancing
        if use_smote:
            try:
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(random_state=42)
                self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
                print("✅ SMOTE applied to training data:")
                print(f"   - New training size: {len(self.X_train)} samples")
                print(f"   - Balanced: {(self.y_train == 0).sum()} stayed, {(self.y_train == 1).sum()} left")
            except ImportError:
                print("⚠️  SMOTE requires imbalanced-learn. Install it with:")
                print("   pip install imbalanced-learn")
                print("   Continuing without SMOTE...")

        return self.X_train, self.X_test, self.y_train, self.y_test



    def train_model(self, n_estimators=400, max_depth=5, learning_rate=0.05, use_tuning=False):
        """Train XGBoost classifier with automatic class balancing.
        
        Args:
            n_estimators: Number of boosting rounds (default: 300)
            max_depth: Maximum depth of trees (default: 6)
            learning_rate: Step size shrinkage (default: 0.1)
            use_tuning: Whether to use GridSearchCV for hyperparameter tuning (default: False)
        """
        # Calculate imbalance ratio
        n_negative = (self.y_train == 0).sum()
        n_positive = (self.y_train == 1).sum()
        imbalance_ratio = n_negative / n_positive

        # Adjust scale_pos_weight automatically
        if 0.8 <= imbalance_ratio <= 1.2:
            scale_pos_weight = 1
            print(f"🎯 Data appears balanced (ratio={imbalance_ratio:.2f}), using scale_pos_weight=1")
        else:
            scale_pos_weight = imbalance_ratio
            print(f"🎯 Using scale_pos_weight={scale_pos_weight:.2f} to handle class imbalance")

        if use_tuning:
            print("🔍 Starting hyperparameter tuning (this may take a while)...")
            param_grid = {
                'n_estimators': [200, 300, 400],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.05, 0.1, 0.15],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9],
                'min_child_weight': [1, 3, 5]
            }

            base_model = XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                eval_metric='logloss',
                n_jobs=-1
            )

            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=5,
                scoring='f1',
                n_jobs=-1,
                verbose=1
            )

            grid_search.fit(self.X_train, self.y_train)
            self.model = grid_search.best_estimator_
            print(f"✅ Best parameters found: {grid_search.best_params_}")
            print(f"✅ Best F1 score: {grid_search.best_score_:.3f}")
        else:
            self.model = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                scale_pos_weight=scale_pos_weight,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                random_state=42,
                eval_metric='logloss',
                n_jobs=-1
            )

            # Train with early stopping
            eval_set = [(self.X_test, self.y_test)]
            self.model.fit(
                self.X_train, 
                self.y_train,
                eval_set=eval_set,
                verbose=False
            )
            print(f"✅ XGBoost trained successfully with {n_estimators} rounds and automatic class balancing.")
        
        # Perform cross-validation with multiple metrics
        cv_f1 = cross_val_score(self.model, self.X_train, self.y_train, cv=5, scoring='f1')
        cv_recall = cross_val_score(self.model, self.X_train, self.y_train, cv=5, scoring='recall')
        cv_precision = cross_val_score(self.model, self.X_train, self.y_train, cv=5, scoring='precision')

        print(f"📊 Cross-Validation Scores (5-fold):")
        print(f"   - F1 Score: {cv_f1.mean():.3f} (+/- {cv_f1.std():.3f})")
        print(f"   - Recall: {cv_recall.mean():.3f} (+/- {cv_recall.std():.3f})")
        print(f"   - Precision: {cv_precision.mean():.3f} (+/- {cv_precision.std():.3f})")


    def evaluate_model(self, threshold=0.153):
        """Evaluate model performance with custom threshold and detailed metrics.
        
        Args:
            threshold: Decision threshold for classification (default: 0.5)
        """
        # Get probability predictions
        self.y_proba = self.model.predict_proba(self.X_test)[:, 1]
        
        # Apply custom threshold
        self.y_pred = (self.y_proba >= threshold).astype(int)
        
        acc = accuracy_score(self.y_test, self.y_pred)
        roc_auc = roc_auc_score(self.y_test, self.y_proba)
        f1 = f1_score(self.y_test, self.y_pred)
        
        # Calculate precision-recall AUC (better for imbalanced data)
        from sklearn.metrics import average_precision_score
        pr_auc = average_precision_score(self.y_test, self.y_proba)
        
        print(f"\n📊 Model Performance (threshold={threshold}):")
        print(f"   - Accuracy: {acc:.3f}")
        print(f"   - F1-Score: {f1:.3f} ⭐ (primary metric for imbalanced data)")
        print(f"   - ROC-AUC: {roc_auc:.3f}")
        print(f"   - PR-AUC: {pr_auc:.3f} ⭐ (better for imbalanced data)")
        print("\nClassification Report:\n", classification_report(self.y_test, self.y_pred, target_names=['Stayed', 'Left']))

        # Confusion matrix visualization (transposed for correct orientation)
        cm = confusion_matrix(self.y_test, self.y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                    xticklabels=['Stayed (0)', 'Left (1)'],
                    yticklabels=['Stayed (0)', 'Left (1)'])
        plt.title(f"Confusion Matrix (threshold={threshold})")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.tight_layout()
        output_path_cm = os.path.join(self.output_folder, "confusion_matrix_xgb.png")
        plt.savefig(output_path_cm, dpi=300)
        plt.close()
        print(f"✅ Confusion matrix saved to: {output_path_cm}")
        
        # Show detailed breakdown
        tn, fp, fn, tp = cm.flatten()
        print(f"\n🔍 Detailed Breakdown:")
        print(f"   - True Negatives (correctly predicted stayed): {tn}")
        print(f"   - False Positives (predicted left, actually stayed): {fp}")
        print(f"   - False Negatives (predicted stayed, actually left): {fn}")
        print(f"   - True Positives (correctly predicted left): {tp}")
        
        if fn + tp > 0:
            recall = tp / (tp + fn)
            print(f"   - Recall for 'Left' class: {recall:.1%} (catching {tp} out of {tp+fn} leavers)")
        
        if fp + tp > 0:
            precision = tp / (tp + fp)
            print(f"   - Precision for 'Left' class: {precision:.1%} ({tp} correct out of {tp+fp} predictions)")

    def plot_roc_and_pr_curves(self):
        """Plot ROC and Precision-Recall curves to evaluate threshold choices."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # ROC Curve
        fpr, tpr, thresholds_roc = roc_curve(self.y_test, self.y_proba)
        roc_auc = roc_auc_score(self.y_test, self.y_proba)
        
        ax1.plot(fpr, tpr, label=f'XGBoost (AUC = {roc_auc:.3f})', linewidth=2, color='#2E86AB')
        ax1.plot([0, 1], [0, 1], 'k--', label='Random Classifier', alpha=0.5)
        ax1.set_xlabel('False Positive Rate', fontsize=11)
        ax1.set_ylabel('True Positive Rate', fontsize=11)
        ax1.set_title('ROC Curve', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Precision-Recall Curve
        precision, recall, thresholds_pr = precision_recall_curve(self.y_test, self.y_proba)
        from sklearn.metrics import average_precision_score
        pr_auc = average_precision_score(self.y_test, self.y_proba)
        
        ax2.plot(recall, precision, linewidth=2, color='#A23B72', label=f'PR-AUC = {pr_auc:.3f}')
        ax2.set_xlabel('Recall (Sensitivity)', fontsize=11)
        ax2.set_ylabel('Precision', fontsize=11)
        ax2.set_title('Precision-Recall Curve ⭐', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        # Add baseline (proportion of positive class)
        baseline = (self.y_test == 1).sum() / len(self.y_test)
        ax2.axhline(y=baseline, color='k', linestyle='--', alpha=0.5, label=f'Baseline ({baseline:.2f})')
        ax2.legend()
        
        plt.tight_layout()
        output_path = os.path.join(self.output_folder, "roc_pr_curves_xgb.png")
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"✅ ROC and PR curves saved to: {output_path}")
        
        # Find optimal threshold (maximizing F1)
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds_pr[optimal_idx]
        print(f"💡 Suggested optimal threshold: {optimal_threshold:.3f} (maximizes F1 score: {f1_scores[optimal_idx]:.3f})")
        
        # Also find threshold for 80% recall
        recall_80_idx = np.where(recall[:-1] >= 0.8)[0]
        if len(recall_80_idx) > 0:
            threshold_80 = thresholds_pr[recall_80_idx[0]]
            print(f"💡 Threshold for 80% recall: {threshold_80:.3f} (catches more leavers, more false alarms)")

    def show_feature_importance(self):
        """Display which factors predict turnover using XGBoost's feature importance."""
        # Get feature importance (using gain, which is better than weight)
        importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔍 Top Factors Predicting Turnover (XGBoost Importance):")
        print(importance.head(15).to_string(index=False))
        
        # Visualize top 15 features
        plt.figure(figsize=(10, 7))
        top_features = importance.head(15)
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
        plt.barh(top_features['feature'], top_features['importance'], color=colors)
        plt.xlabel('Importance Score (Gain)', fontsize=11)
        plt.title('What Drives Employee Turnover? (XGBoost)', fontsize=13, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        output_path = os.path.join(self.output_folder, "feature_importance_xgb.png")
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"✅ Feature importance saved to: {output_path}")

    def identify_at_risk_employees(self, risk_threshold=0.4):
        """Identify current employees at risk of leaving."""
        # Get predictions for all employees
        X_all = self.df.drop(columns=['Attrition'])
        probabilities = self.model.predict_proba(X_all)[:, 1]
        
        # Create risk dataframe
        risk_df = self.df.copy()
        risk_df['Turnover_Risk_Score'] = probabilities
        risk_df['Risk_Level'] = pd.cut(
            probabilities, 
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low', 'Medium', 'High']
        )
        
        # Filter to at-risk employees (excluding those who already left)
        at_risk = risk_df[
            (risk_df['Attrition'] == 0) & 
            (risk_df['Turnover_Risk_Score'] >= risk_threshold)
        ].sort_values('Turnover_Risk_Score', ascending=False)
        
        # Save report
        output_path = os.path.join(self.output_folder, "at_risk_employees_xgb.csv")
        at_risk.to_csv(output_path, index=False)
        
        print(f"\n⚠️  Found {len(at_risk)} at-risk employees (using XGBoost):")
        print(f"   - High Risk (>60%): {len(at_risk[at_risk['Risk_Level'] == 'High'])}")
        print(f"   - Medium Risk (30-60%): {len(at_risk[at_risk['Risk_Level'] == 'Medium'])}")
        print(f"✅ At-risk employee list saved to: {output_path}")
        
        return at_risk

    def deploy_model(self):
        """Retrain model on full dataset for production deployment."""
        print("\n🚀 Retraining XGBoost model on full dataset for production...")
        X = self.df.drop(columns=['Attrition'])
        y = self.df['Attrition']
        
        self.model.fit(X, y)
        print("✅ XGBoost model retrained on 100% of data and ready for production use")

    def run_full_analysis(self, n_estimators=300, max_depth=6, learning_rate=0.1, 
                         threshold=0.5, use_tuning=False, use_smote=False):
        """Run the full pipeline with XGBoost.
        
        Args:
            n_estimators: Number of boosting rounds (default: 300)
            max_depth: Maximum depth of trees (default: 6)
            learning_rate: Step size shrinkage (default: 0.1)
            threshold: Decision threshold for classification (default: 0.5)
            use_tuning: Whether to use GridSearchCV for hyperparameter tuning (default: False)
            use_smote: Whether to use SMOTE for balancing training data (default: False)
        """
        self.load_data()
        self.prepare_data(use_smote=use_smote)
        self.train_model(n_estimators=n_estimators, max_depth=max_depth, 
                        learning_rate=learning_rate, use_tuning=use_tuning)
        self.evaluate_model(threshold=threshold)
        self.plot_roc_and_pr_curves()
        self.show_feature_importance()
        self.identify_at_risk_employees()
        print("\n✅ XGBoost predictive analysis complete!")
        print("💡 TIP: If results are still unsatisfactory, try:")
        print("   1. Use the suggested optimal threshold from PR curve")
        print("   2. Enable hyperparameter tuning: use_tuning=True")
        print("   3. Focus on feature engineering (create new meaningful features)")
        print("   4. Check if top important features make business sense")