import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

class CorrelativeAnalysis:
    def __init__(self, data: pd.DataFrame):
        self.data = data

    def calculate_correlation(self):
        """Calculate Pearson correlation between numeric variables."""
        corr_matrix = self.data.corr(numeric_only=True)
        return corr_matrix

    def plot_heatmap(self, corr_matrix, save_path=None):
        """Plot a heatmap of the correlation matrix."""
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            corr_matrix, 
            annot=True, 
            cmap='coolwarm', 
            fmt=".2f", 
            linewidths=0.5,
            center=0,  # Center colormap at 0 for better contrast
            square=True,  # Make cells square
            cbar_kws={"shrink": 0.8}
        )
        plt.title("Correlation Heatmap - HR Analytics", fontsize=14, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Heatmap saved to {save_path}")
        else:
            plt.show()

    def generate_report(self, corr_matrix, strong_threshold=0.5, moderate_threshold=0.3, save_path=None):
        """
        Generate a plain-language correlation report with strong and moderate correlations.
        Args:
            corr_matrix (pd.DataFrame): Correlation matrix to analyze.
            strong_threshold (float): Minimum absolute correlation to report as strong (default 0.5).
            moderate_threshold (float): Minimum absolute correlation to report as moderate (default 0.3).
            save_path (str, optional): File path to save the report as a text file.
        Returns:
            report_text (str): Generated report as a string.
        """
        report_lines = ["=" * 60]
        report_lines.append("CORRELATION ANALYSIS REPORT")
        report_lines.append("=" * 60)
        report_lines.append(f"\nTotal variables analyzed: {len(corr_matrix.columns)}")
        report_lines.append(f"Strong threshold: |r| >= {strong_threshold}")  # Changed ≥ to >=
        report_lines.append(f"Moderate threshold: |r| >= {moderate_threshold}")  # Changed ≥ to >=
        report_lines.append("\n" + "-" * 60)
        report_lines.append("KEY CORRELATIONS")
        report_lines.append("-" * 60 + "\n")

        reported_pairs = set()
        strong_corrs = []
        moderate_corrs = []

        for col1 in corr_matrix.columns:
            for col2 in corr_matrix.columns:
                if col1 != col2 and (col2, col1) not in reported_pairs:
                    corr_value = corr_matrix.loc[col1, col2]
                    direction = "positive" if corr_value > 0 else "negative"
                    
                    if abs(corr_value) >= strong_threshold:
                        line = f"- {col1} and {col2} have a strong {direction} correlation ({corr_value:.2f})"
                        strong_corrs.append(line)
                        reported_pairs.add((col1, col2))
                    elif abs(corr_value) >= moderate_threshold:
                        line = f"- {col1} and {col2} have a moderate {direction} correlation ({corr_value:.2f})"
                        moderate_corrs.append(line)
                        reported_pairs.add((col1, col2))

        if strong_corrs:
            report_lines.append("STRONG CORRELATIONS:")
            report_lines.extend(strong_corrs)
            report_lines.append("")
        
        if moderate_corrs:
            report_lines.append("MODERATE CORRELATIONS:")
            report_lines.extend(moderate_corrs)
            report_lines.append("")
        
        if not strong_corrs and not moderate_corrs:
            report_lines.append("No significant correlations found above the threshold.\n")

        report_lines.append("-" * 60)
        report_lines.append(f"Total correlations found: {len(strong_corrs) + len(moderate_corrs)}")
        report_lines.append(f"  - Strong: {len(strong_corrs)}")
        report_lines.append(f"  - Moderate: {len(moderate_corrs)}")
        report_lines.append("=" * 60)

        report_text = "\n".join(report_lines)

        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:  # FIX HERE
                f.write(report_text)
            print(f"Correlation report saved to: {save_path}")  # Removed emoji for consistency

        return report_text

    def analyze_human_capital_theory(self, corr_matrix):
        """
        Analyze correlations specifically for Human Capital Theory insights.
        Returns a structured interpretation of education, experience, and training effects.
        """
        hc_report = []
        hc_report.append("\n" + "=" * 60)
        hc_report.append("HUMAN CAPITAL THEORY ANALYSIS")
        hc_report.append("=" * 60 + "\n")

        # Define key relationships to check
        investments = ['Education', 'TrainingTimesLastYear', 'TotalWorkingYears', 
                      'YearsAtCompany', 'YearsInCurrentRole', 'Age']
        outcomes = ['MonthlyIncome', 'JobLevel', 'PercentSalaryHike']

        # Check which variables exist in the matrix
        available_investments = [inv for inv in investments if inv in corr_matrix.columns]
        available_outcomes = [out for out in outcomes if out in corr_matrix.columns]

        if not available_investments or not available_outcomes:
            hc_report.append("⚠️  Required variables not found in dataset.\n")
            return "\n".join(hc_report)

        hc_report.append("1. RETURNS TO EDUCATION:")
        hc_report.append("-" * 40)
        if 'Education' in corr_matrix.columns:
            for outcome in available_outcomes:
                corr_val = corr_matrix.loc['Education', outcome]
                interpretation = self._interpret_hc_correlation(corr_val, 'Education', outcome)
                hc_report.append(f"   {interpretation}")
        hc_report.append("")

        hc_report.append("2. RETURNS TO EXPERIENCE:")
        hc_report.append("-" * 40)
        experience_vars = ['TotalWorkingYears', 'YearsAtCompany', 'Age']
        for exp_var in experience_vars:
            if exp_var in corr_matrix.columns:
                for outcome in available_outcomes:
                    corr_val = corr_matrix.loc[exp_var, outcome]
                    interpretation = self._interpret_hc_correlation(corr_val, exp_var, outcome)
                    hc_report.append(f"   {interpretation}")
        hc_report.append("")

        hc_report.append("3. RETURNS TO TRAINING:")
        hc_report.append("-" * 40)
        if 'TrainingTimesLastYear' in corr_matrix.columns:
            for outcome in available_outcomes:
                corr_val = corr_matrix.loc['TrainingTimesLastYear', outcome]
                interpretation = self._interpret_hc_correlation(corr_val, 'TrainingTimesLastYear', outcome)
                hc_report.append(f"   {interpretation}")
        hc_report.append("")

        hc_report.append("=" * 60)
        hc_report.append("SUMMARY:")
        hc_report.append(self._generate_hc_summary(corr_matrix, available_investments, available_outcomes))
        hc_report.append("=" * 60 + "\n")

        return "\n".join(hc_report)

    def _interpret_hc_correlation(self, corr_value, investment, outcome):
        """Helper method to interpret individual HC correlations."""
        abs_corr = abs(corr_value)
        
        if abs_corr >= 0.7:
            strength = "STRONG"
            symbol = "✅"
        elif abs_corr >= 0.5:
            strength = "MODERATE"
            symbol = "✓"
        elif abs_corr >= 0.3:
            strength = "WEAK"
            symbol = "~"
        else:
            strength = "NEGLIGIBLE"
            symbol = "✗"
        
        direction = "positive" if corr_value > 0 else "negative"
        
        return f"{symbol} {investment} → {outcome}: {corr_value:.3f} ({strength} {direction})"

    def _generate_hc_summary(self, corr_matrix, investments, outcomes):
        """Generate overall summary of HC theory support."""
        summary_lines = []
        
        # Count strong positive correlations
        strong_count = 0
        for inv in investments:
            for out in outcomes:
                if inv in corr_matrix.columns and out in corr_matrix.columns:
                    if corr_matrix.loc[inv, out] >= 0.5:
                        strong_count += 1
        
        if strong_count >= 5:
            summary_lines.append("✅ Strong support for Human Capital Theory")
            summary_lines.append("   Investments in education/experience show clear returns")
        elif strong_count >= 2:
            summary_lines.append("✓ Moderate support for Human Capital Theory")
            summary_lines.append("   Some human capital investments pay off")
        else:
            summary_lines.append("⚠️  Weak support for Human Capital Theory")
            summary_lines.append("   Other factors may drive outcomes more than HC investments")
        
        return "\n".join(summary_lines)