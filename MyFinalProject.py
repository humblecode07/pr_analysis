from util.data_curation import DataCurator
from util.data_cleaning import DataCleaner
from analyses.correlation_analysis import CorrelativeAnalysis
from analyses.descriptive_analysis import DescriptiveAnalysis
from analyses.predictive_analysis import PredictiveAnalyzer
import os

def main():
    dataset_path = "data/HR_Analytics.csv"
    
    # Clean the data
    cleaner = DataCleaner(dataset_path)
    clean_data = cleaner.clean()
    
    # Save cleaned data to a file first
    os.makedirs("./outputs/sub_datasets", exist_ok=True)
    cleaned_path = "./outputs/cleaned_data.csv"
    clean_data.to_csv(cleaned_path, index=False)
    print(f"✅ Cleaned data saved to {cleaned_path}")
    
    # Now pass the FILE PATH to DataCurator
    curator = DataCurator(cleaned_path, "./outputs/sub_datasets")  # ✅ Pass file path
    curator.load_data()
    curated_df = curator.curate_for_correlation()
    desc_df = curator.curate_for_descriptive()

    # Correlation Analysis
    analysis = CorrelativeAnalysis(curated_df)
    corr_matrix = analysis.calculate_correlation()

    analysis.plot_heatmap(corr_matrix, save_path="./outputs/correlation_heatmap.png")

    report = analysis.generate_report(corr_matrix, save_path="./outputs/correlation_report.txt")
    print(report)
    
    # Descriptive Analysis
    desc_analysis = DescriptiveAnalysis(desc_df)
    desc_analysis.summary()
    desc_analysis.attrition_rates()
    desc_analysis.visualize_distribution()
    print("Descriptive analysis complete.")
        
    # # Predictive Analysis
    analyzer_rf = PredictiveAnalyzer("./outputs/sub_datasets/predictive_dataset.csv", output_folder="./outputs")
    analyzer_rf.run_full_analysis(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        threshold=0.261,
        use_tuning=True,
        use_smote=False
    )
    
if __name__ == "__main__":
   main()