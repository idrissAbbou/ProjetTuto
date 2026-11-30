import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Set plot style
sns.set_theme(style="whitegrid")

# Load data
df = pd.read_csv('/home/xana/ProjetTuto/creditcard.csv')

# 1. Dataset Structure
structure = {
    "rows": len(df),
    "columns": len(df.columns),
    "missing_values": int(df.isnull().sum().sum()),
    "columns_list": list(df.columns),
    "data_types": df.dtypes.astype(str).to_dict()
}

# 2. Class Distribution
class_counts = df['Class'].value_counts()
class_dist = {
    "legitimate": int(class_counts[0]),
    "fraudulent": int(class_counts[1]),
    "fraud_percentage": float(class_counts[1] / len(df) * 100)
}

# 3. Summary Statistics
summary_stats = df[['Time', 'Amount', 'Class']].describe().to_dict()

# 4. Correlation with Class
correlations = df.corr()['Class'].sort_values(ascending=False)
top_pos_corr = correlations.head(5).to_dict()
top_neg_corr = correlations.tail(5).to_dict()

with open('/home/xana/ProjetTuto/eda_results.json', 'w') as f:
    json.dump({
        "structure": structure,
        "class_distribution": class_dist,
        "summary_statistics": summary_stats,
        "top_positive_correlations": top_pos_corr,
        "top_negative_correlations": top_neg_corr
    }, f, indent=4)

# Visualizations
# Distribution of fraudulent vs non-fraudulent
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Class')
plt.title('Distribution of Legitimate vs Fraudulent Transactions')
plt.xlabel('Class (0: Legitimate, 1: Fraudulent)')
plt.ylabel('Count')
plt.yscale('log')
plt.savefig('/home/xana/ProjetTuto/class_distribution.png')
plt.close()

# Histograms of Amount and Time
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df['Time'], bins=50, ax=axes[0], color='blue', kde=False)
axes[0].set_title('Distribution of Transaction Time')
axes[0].set_xlabel('Time (seconds)')
axes[0].set_ylabel('Count')

sns.histplot(df[df['Amount'] < 2000]['Amount'], bins=50, ax=axes[1], color='green', kde=False)
axes[1].set_title('Distribution of Transaction Amount (Zoomed < 2000)')
axes[1].set_xlabel('Amount')
axes[1].set_ylabel('Count')
plt.savefig('/home/xana/ProjetTuto/time_amount_histograms.png')
plt.close()

# Boxplots comparing Amount for fraud and non-fraud classes
plt.figure(figsize=(8, 6))
sns.boxplot(x='Class', y='Amount', data=df[df['Amount'] < 500])
plt.title('Transaction Amount by Class (Zoomed < 500)')
plt.xlabel('Class (0: Legitimate, 1: Fraudulent)')
plt.savefig('/home/xana/ProjetTuto/amount_boxplot.png')
plt.close()

# Correlation heatmap
plt.figure(figsize=(24, 20))
corr = df.corr()
sns.heatmap(corr, cmap='coolwarm_r', annot_kws={'size': 10})
plt.title('Correlation Heatmap')
plt.savefig('/home/xana/ProjetTuto/correlation_heatmap.png')
plt.close()

# Identify features most correlated with fraud (e.g. V17, V14, V12 vs V11, V4)
# Pairwise scatter plots for top features
top_features = ['V17', 'V14', 'V12', 'V11']
sample_df = df.sample(frac=0.1, random_state=42) # sample to speed up scatterplot
sns.pairplot(sample_df, vars=top_features, hue='Class', diag_kind='kde', plot_kws={'alpha':0.5})
plt.savefig('/home/xana/ProjetTuto/pairwise_scatter.png')
plt.close()

print("EDA completed successfully.")
