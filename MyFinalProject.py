from util.data_curation import DataCurator
from analyses.correlation_analysis import CorrelativeAnalysis
from analyses.predictive_analysis import PredictiveAnalyzer

def main():
    # Step 1: Load and curate dataset
    curator = DataCurator("./data/HR_analytics.csv", "./outputs/sub_datasets")
    curator.load_data()
    curated_df = curator.curate_for_correlation()

    # Step 2: Perform correlation analysis
    analysis = CorrelativeAnalysis(curated_df)
    corr_matrix = analysis.calculate_correlation()

    # Step 3: Visualize correlation heatmap
    analysis.plot_heatmap(corr_matrix, save_path="./outputs/correlation_heatmap.png")

    report = analysis.generate_report(corr_matrix, save_path="./outputs/correlation_report.txt")
    print(report)
    
    # Descriptive
    
    # Predictive
    
    df_pred = curator.curate_for_predictive()

    analyzer_rf = PredictiveAnalyzer("./outputs/sub_datasets/predictive_dataset.csv", output_folder="./outputs")
    analyzer_rf.run_full_analysis(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        threshold=0.261,
        use_tuning=True,  # ← Let it search for optimal params
        use_smote=False
    )
    
if __name__ == "__main__":
   main()