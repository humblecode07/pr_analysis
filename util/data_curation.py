import pandas as pd
import os

class DataCurator:
    def __init__(self, input_file: str, output_folder: str = "."):
        self.input_file = input_file
        self.output_folder = output_folder
        self.df = None

    def load_data(self):
        """Load dataset from CSV."""
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"Dataset not found: {self.input_file}")
        self.df = pd.read_csv(self.input_file)
        print(f"✅ Loaded dataset with {len(self.df)} rows and {len(self.df.columns)} columns.")

    def curate_for_correlation(self):
        """Filter and clean data for correlation analysis."""
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")

        # Numeric columns suitable for correlation
        selected_columns = [
            "Age",
            "Education", 
            "TrainingTimesLastYear",
            "TotalWorkingYears", 
            "YearsAtCompany", 
            "YearsInCurrentRole",
            "YearsSinceLastPromotion", 
            "MonthlyIncome",  
            "PercentSalaryHike",
            "NumCompaniesWorked",
        ]
        
        # Keep categorical for reference (not for correlation)
        categorical_columns = ["EducationField", "JobRole"]

        df_corr = self.df[selected_columns + categorical_columns].copy()
        df_corr.dropna(inplace=True)

        output_path = os.path.join(self.output_folder, "correlation_dataset.csv")
        df_corr.to_csv(output_path, index=False)

        print(f"✅ Correlation dataset saved to: {output_path}")
        print(f"📊 Dataset shape: {df_corr.shape}")
        print(f"📋 Numeric columns for correlation: {len(selected_columns)}")

        return df_corr
    
    def curate_for_descriptive(self):
        """Prepare dataset for descriptive analysis."""
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        selected_cols = ['Department', 'JobRole', 'Age', 'MonthlyIncome', 'Attrition']
        available_cols = [col for col in selected_cols if col in self.df.columns]
        
        df_desc = self.df[available_cols].copy()
        df_desc.dropna(inplace=True)
        
        output_path = os.path.join(self.output_folder, "description_dataset.csv")
        os.makedirs(self.output_folder, exist_ok=True)
        df_desc.to_csv(output_path, index=False)
        
        print(f"✅ Descriptive dataset saved to: {output_path}")
        print(f"📊 Dataset shape: {df_desc.shape}")
        return df_desc

    def curate_for_predictive(self):
        """Prepare dataset for predictive attrition analysis with feature engineering."""
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")

        # Select base columns
        selected_columns = [
            "Attrition",
            "MonthlyIncome",
            "OverTime",
            "JobSatisfaction",
            "EnvironmentSatisfaction",
            "Age",
            "TotalWorkingYears",
        ]

        df_pred = self.df[selected_columns].copy()

        # Encode binary variables FIRST (before feature engineering)
        binary_map = {"Yes": 1, "No": 0}
        if "Attrition" in df_pred.columns:
            df_pred["Attrition"] = df_pred["Attrition"].map(binary_map)
        if "OverTime" in df_pred.columns:
            df_pred["OverTime"] = df_pred["OverTime"].map(binary_map)

        # Drop missing values before engineering
        df_pred.dropna(inplace=True)

        # NOW add engineered features
        df_pred = self._engineer_features(df_pred)

        # Save curated dataset
        output_path = os.path.join(self.output_folder, "predictive_dataset.csv")
        df_pred.to_csv(output_path, index=False)

        print(f"✅ Predictive dataset saved to: {output_path}")
        print(f"📊 Dataset shape: {df_pred.shape}")
        print(f"📊 Features: {len(df_pred.columns)-1} (6 original + {len(df_pred.columns)-7} engineered)")

        return df_pred

    def _engineer_features(self, df):
        """Create interaction and non-linear features."""
        print("🔧 Engineering features...")
        
        # 1. Satisfaction interactions
        df['LowSat_Overtime'] = ((df['JobSatisfaction'] <= 2) & 
                                (df['OverTime'] == 1)).astype(int)
        df['Satisfaction_Product'] = df['EnvironmentSatisfaction'] * df['JobSatisfaction']
        
        # 2. Income ratios (underpaid indicators)
        df['Income_Per_Age'] = df['MonthlyIncome'] / (df['Age'] + 1)
        df['Income_Per_Experience'] = df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)
        
        # 3. Age groups (capture non-linear age effects)
        df['Is_EarlyCareer'] = (df['Age'] < 30).astype(int)
        df['Is_MidCareer'] = ((df['Age'] >= 30) & (df['Age'] < 45)).astype(int)
        
        # 4. Experience non-linearity
        df['Experience_Squared'] = df['TotalWorkingYears'] ** 2
        df['Low_Experience'] = (df['TotalWorkingYears'] < 5).astype(int)
        
        # 5. Combined dissatisfaction
        df['Total_Dissatisfaction'] = (5 - df['JobSatisfaction']) + (5 - df['EnvironmentSatisfaction'])
        
        # 6. High-risk profiles
        df['HighRisk_Profile'] = ((df['OverTime'] == 1) & 
                                (df['JobSatisfaction'] <= 2) &
                                (df['MonthlyIncome'] < df['MonthlyIncome'].median())).astype(int)
        
        df['Young_Overworked'] = ((df['Age'] < 30) & (df['OverTime'] == 1)).astype(int)
        
        print(f"   ✅ Created {len(df.columns) - 7} new features")
        
        return df
