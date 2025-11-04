import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
import missingno as msno
import os
from pathlib import Path

class DiabetesDataPreprocessor:
    def __init__(self, data_path=None):
        # Get the project root directory
        self.project_root = Path(__file__).parent.parent
        self.data_path = data_path or self.project_root / 'data' / 'Diabetes Missing Data.csv'
        self.results_dir = self.project_root / 'results'
        self.df = None
        self.df_cleaned = None
        self.df_processed = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Phase 1: Load and understand data"""
        print("=== PHASE 1: DATA COLLECTION & UNDERSTANDING ===")
        
        # Check if file exists
        if not os.path.exists(self.data_path):
            print(f"File not found: {self.data_path}")
            print("Creating sample data for demonstration...")
            self._create_sample_data()
        
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {self.df.shape}")
        print("\nData types:")
        print(self.df.dtypes)
        print("\nMissing values:")
        print(self.df.isnull().sum())
        return self.df
    
    def _create_sample_data(self):
        """Create sample diabetes data if file doesn't exist"""
        # Create sample data based on the provided dataset structure
        sample_data = {
            'Pregnant': [6, 1, 8, 1, 0, 5, 3, 10, 2, 8],
            'Glucose': [148, 85, 183, 89, 137, 116, 78, 115, 197, 125],
            'Diastolic_BP': [72, 66, 64, 66, 40, 74, 50, 0, 70, 96],
            'Skin_Fold': [35, 29, 0, 23, 35, 0, 32, 0, 45, 0],
            'Serum_Insulin': [0, 0, 0, 94, 168, 0, 88, 0, 543, 0],
            'BMI': [33.6, 26.6, 23.3, 28.1, 43.1, 25.6, 31.0, 35.3, 30.5, 0],
            'Diabetes_Pedigree': [0.627, 0.351, 0.672, 0.167, 2.288, 0.201, 0.248, 0.134, 0.158, 0.232],
            'Age': [50, 31, 32, 21, 33, 30, 26, 29, 53, 54],
            'Class': [1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
        }
        
        # Create data directory if it doesn't exist
        os.makedirs(self.project_root / 'data', exist_ok=True)
        
        df_sample = pd.DataFrame(sample_data)
        df_sample.to_csv(self.data_path, index=False)
        print(f"Sample data created at: {self.data_path}")
        return df_sample
    
    def initial_analysis(self):
        """Perform initial data analysis"""
        print("\n=== INITIAL DATA ANALYSIS ===")
        print("\nDescriptive statistics:")
        print(self.df.describe())
        
        # Check zeros in biological features
        bio_features = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']
        print("\nZero values in biological features:")
        for feature in bio_features:
            zero_count = (self.df[feature] == 0).sum()
            zero_percent = (zero_count / len(self.df)) * 100
            print(f"{feature}: {zero_count} zeros ({zero_percent:.1f}%)")
        
        # Class distribution
        print(f"\nClass distribution:")
        class_counts = self.df['Class'].value_counts()
        print(class_counts)
        imbalance_ratio = class_counts[0] / class_counts[1] if len(class_counts) > 1 else 0
        print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        # Correlation matrix
        plt.figure(figsize=(9, 7))
        correlation_matrix = self.df.corr(numeric_only=True)
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f',
                   square=True, cbar_kws={"shrink": .8})
        plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.results_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_missing_data(self):
        """Visualize missing data patterns"""
        # Create separate figures for missingno plots to avoid layout issues
        fig1 = plt.figure(figsize=(15, 7))
        msno.matrix(self.df)
        plt.title('Missing Data Pattern', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.results_dir / 'missing_data_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        fig2 = plt.figure(figsize=(10, 6))
        msno.bar(self.df)
        plt.title('Missing Values per Feature', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.results_dir / 'missing_data_bar.png', dpi=50, bbox_inches='tight')
        plt.show()
    
    def clean_data(self):
        """Phase 2: Data cleaning"""
        print("\n=== PHASE 2: DATA CLEANING ===")
        self.df_cleaned = self.df.copy()
        
        # Replace biological impossibilities with NaN
        bio_features = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']
        for feature in bio_features:
            zero_mask = self.df_cleaned[feature] == 0
            self.df_cleaned.loc[zero_mask, feature] = np.nan
            print(f"Replaced {zero_mask.sum()} zeros with NaN in {feature}")
        
        # Impute missing values using KNN
        print("\nImputing missing values using KNN Imputer...")
        imputer = KNNImputer(n_neighbors=5)
        features_to_impute = self.df_cleaned.columns.drop('Class') if 'Class' in self.df_cleaned.columns else self.df_cleaned.columns
        self.df_cleaned[features_to_impute] = imputer.fit_transform(self.df_cleaned[features_to_impute])
        
        print("\nMissing values after cleaning:")
        print(self.df_cleaned.isnull().sum())
        
        return self.df_cleaned
    
    def handle_outliers(self):
        """Handle outliers using IQR method"""
        print("\nHandling outliers using IQR method...")
        numerical_features = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI', 'Age']
        
        for feature in numerical_features:
            if feature in self.df_cleaned.columns:
                Q1 = self.df_cleaned[feature].quantile(0.25)
                Q3 = self.df_cleaned[feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((self.df_cleaned[feature] < lower_bound) | 
                           (self.df_cleaned[feature] > upper_bound))
                print(f"Capped {outliers.sum()} outliers in {feature}")
                
                self.df_cleaned[feature] = np.clip(self.df_cleaned[feature], lower_bound, upper_bound)
    
    def transform_data(self):
        """Phase 3: Data transformation"""
        print("\n=== PHASE 3: DATA TRANSFORMATION ===")
        self.df_processed = self.df_cleaned.copy()
        
        # Feature engineering
        # Age groups
        bins = [0, 35, 50, 65, 100]
        labels = ['Young', 'Middle_Aged', 'Senior', 'Elderly']
        self.df_processed['Age_Group'] = pd.cut(self.df_processed['Age'], bins=bins, labels=labels)
        
        # BMI categories
        bmi_bins = [0, 18.5, 25, 30, 100]
        bmi_labels = ['Underweight', 'Normal', 'Overweight', 'Obese']
        self.df_processed['BMI_Category'] = pd.cut(self.df_processed['BMI'], bins=bmi_bins, labels=bmi_labels)
        
        # Glucose categories
        glucose_bins = [0, 70, 100, 125, 300]
        glucose_labels = ['Low', 'Normal', 'Prediabetic', 'Diabetic']
        self.df_processed['Glucose_Category'] = pd.cut(self.df_processed['Glucose'], 
                                                     bins=glucose_bins, labels=glucose_labels)
        
        # Label encoding
        le = LabelEncoder()
        categorical_features = ['Age_Group', 'BMI_Category', 'Glucose_Category']
        
        for feature in categorical_features:
            encoded_col = f"{feature}_Encoded"
            self.df_processed[encoded_col] = le.fit_transform(self.df_processed[feature].astype(str))
        
        # Scale numerical features
        numerical_features = ['Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold', 
                            'Serum_Insulin', 'BMI', 'Diabetes_Pedigree', 'Age']
        existing_numerical = [f for f in numerical_features if f in self.df_processed.columns]
        
        self.df_processed[existing_numerical] = self.scaler.fit_transform(
            self.df_processed[existing_numerical])
        
        print("Created new features:")
        print(f"- Age_Group, BMI_Category, Glucose_Category")
        print(f"- Encoded versions of categorical features")
        print(f"- Scaled numerical features")
        
        return self.df_processed
    
    def reduce_data(self):
        """Phase 4: Data reduction"""
        print("\n=== PHASE 4: DATA REDUCTION ===")
        
        # Feature selection
        feature_candidates = ['Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 
                           'BMI', 'Diabetes_Pedigree', 'Age', 'Age_Group_Encoded', 
                           'BMI_Category_Encoded', 'Glucose_Category_Encoded']
        
        available_features = [f for f in feature_candidates if f in self.df_processed.columns]
        X = self.df_processed[available_features]
        y = self.df_processed['Class']
        
        # Mutual information feature selection
        k = min(8, len(available_features))
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
        X_selected = selector.fit_transform(X, y)
        selected_features = X.columns[selector.get_support()]
        
        print(f"Selected {k} features:")
        print(list(selected_features))
        
        # PCA
        pca = PCA()
        X_pca = pca.fit_transform(X_selected)
        
        # Plot explained variance with better layout
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.bar(range(1, len(pca.explained_variance_ratio_) + 1), 
                pca.explained_variance_ratio_, alpha=0.7, color='skyblue')
        plt.xlabel('Principal Components')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Individual Explained Variance')
        plt.grid(alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(range(1, len(pca.explained_variance_ratio_) + 1), 
                np.cumsum(pca.explained_variance_ratio_), marker='o', linewidth=2, color='orange')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('Cumulative Explained Variance')
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'pca_variance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Variance explained by components:")
        for i, var in enumerate(np.cumsum(pca.explained_variance_ratio_)):
            print(f"Component {i+1}: {var:.3f}")
        
        return X_selected, selected_features
    
    def handle_imbalance(self):
        """Phase 5: Handle class imbalance"""
        print("\n=== PHASE 5: HANDLING CLASS IMBALANCE ===")
        
        # Use only numerical features for SMOTE (exclude categorical string columns)
        numerical_features = ['Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold', 
                            'Serum_Insulin', 'BMI', 'Diabetes_Pedigree', 'Age',
                            'Age_Group_Encoded', 'BMI_Category_Encoded', 'Glucose_Category_Encoded']
        
        available_features = [f for f in numerical_features if f in self.df_processed.columns]
        features = self.df_processed[available_features]
        target = self.df_processed['Class']
        
        print("Original class distribution:")
        original_counts = target.value_counts()
        print(original_counts)
        
        if len(original_counts) > 1:
            imbalance_ratio = original_counts[0] / original_counts[1]
            print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
            
            # Apply SMOTE
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(features, target)
            
            print("\nAfter SMOTE resampling:")
            resampled_counts = pd.Series(y_resampled).value_counts()
            print(resampled_counts)
            
            # Create balanced dataset with all original columns
            balanced_df = pd.DataFrame(X_resampled, columns=features.columns)
            balanced_df['Class'] = y_resampled
            
            # Add back the categorical columns by recreating them from the encoded versions
            # Age_Group from Age_Group_Encoded
            age_mapping = {0: 'Young', 1: 'Middle_Aged', 2: 'Senior', 3: 'Elderly'}
            balanced_df['Age_Group'] = balanced_df['Age_Group_Encoded'].map(age_mapping)
            
            # BMI_Category from BMI_Category_Encoded
            bmi_mapping = {0: 'Underweight', 1: 'Normal', 2: 'Overweight', 3: 'Obese'}
            balanced_df['BMI_Category'] = balanced_df['BMI_Category_Encoded'].map(bmi_mapping)
            
            # Glucose_Category from Glucose_Category_Encoded
            glucose_mapping = {0: 'Low', 1: 'Normal', 2: 'Prediabetic', 3: 'Diabetic'}
            balanced_df['Glucose_Category'] = balanced_df['Glucose_Category_Encoded'].map(glucose_mapping)
            
        else:
            print("Only one class present, skipping SMOTE")
            balanced_df = self.df_processed.copy()
        
        return balanced_df
    
    def save_results(self, final_df):
        """Save processed data and results"""
        # Ensure results directory exists
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Save processed dataset
        final_df.to_csv(self.results_dir / 'Diabetes_Processed_Data.csv', index=False)
        
        # Create data dictionary
        data_dict = {
            'Feature': [
                'Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin',
                'BMI', 'Diabetes_Pedigree', 'Age', 'Age_Group', 'BMI_Category',
                'Glucose_Category', 'Age_Group_Encoded', 'BMI_Category_Encoded',
                'Glucose_Category_Encoded', 'Class'
            ],
            'Description': [
                'Number of times pregnant',
                'Plasma glucose concentration (mg/dL) - Standardized',
                'Diastolic blood pressure (mm Hg) - Standardized',
                'Triceps skin fold thickness (mm) - Standardized',
                '2-Hour serum insulin (mu U/ml) - Standardized',
                'Body mass index (kg/m²) - Standardized',
                'Diabetes pedigree function - Standardized',
                'Age in years - Standardized',
                'Categorical age groups (Young, Middle_Aged, Senior, Elderly)',
                'BMI categories (Underweight, Normal, Overweight, Obese)',
                'Glucose level categories (Low, Normal, Prediabetic, Diabetic)',
                'Encoded age groups (0-3)',
                'Encoded BMI categories (0-3)',
                'Encoded glucose categories (0-3)',
                'Target variable (0 = non-diabetic, 1 = diabetic)'
            ],
            'Data Type': [
                'Integer', 'Continuous', 'Continuous', 'Continuous', 'Continuous',
                'Continuous', 'Continuous', 'Integer', 'Categorical', 'Categorical',
                'Categorical', 'Ordinal', 'Ordinal', 'Ordinal', 'Binary'
            ]
        }
        
        pd.DataFrame(data_dict).to_csv(self.results_dir / 'Diabetes_Data_Dictionary.csv', index=False)
        
        # Save processing summary
        summary = {
            'Original Samples': len(self.df),
            'Processed Samples': len(final_df),
            'Original Features': len(self.df.columns),
            'Processed Features': len(final_df.columns),
            'Original Missing Values': self.df.isnull().sum().sum(),
            'Final Missing Values': final_df.isnull().sum().sum(),
            'Original Class 0': self.df['Class'].value_counts().get(0, 0),
            'Original Class 1': self.df['Class'].value_counts().get(1, 0),
            'Final Class 0': final_df['Class'].value_counts().get(0, 0),
            'Final Class 1': final_df['Class'].value_counts().get(1, 0),
        }
        
        pd.DataFrame([summary]).to_csv(self.results_dir / 'processing_summary.csv', index=False)
        
        print(f"\nResults saved to {self.results_dir}:")
        print("- Diabetes_Processed_Data.csv")
        print("- Diabetes_Data_Dictionary.csv")
        print("- processing_summary.csv")
        print("- Various visualization plots")
    
    def run_pipeline(self):
        """Run complete data preparation pipeline"""
        print("Starting Diabetes Data Preparation Pipeline...")
        print(f"Data path: {self.data_path}")
        print(f"Results directory: {self.results_dir}")
        
        # Ensure results directory exists
        os.makedirs(self.results_dir, exist_ok=True)
        
        try:
            # Phase 1: Data Collection & Understanding
            self.load_data()
            self.initial_analysis()
            self.visualize_missing_data()
            
            # Phase 2: Data Cleaning
            self.clean_data()
            self.handle_outliers()
            
            # Phase 3: Data Transformation
            self.transform_data()
            
            # Phase 4: Data Reduction
            self.reduce_data()
            
            # Phase 5: Data Imbalance Handling
            final_df = self.handle_imbalance()
            
            # Save results
            self.save_results(final_df)
            
            print(f"\n=== PIPELINE COMPLETED SUCCESSFULLY ===")
            print(f"Final dataset shape: {final_df.shape}")
            print(f"Class distribution: {final_df['Class'].value_counts().to_dict()}")
            
            return final_df
            
        except Exception as e:
            print(f"Error in pipeline: {e}")
            raise

if __name__ == "__main__":
    preprocessor = DiabetesDataPreprocessor()
    final_data = preprocessor.run_pipeline()