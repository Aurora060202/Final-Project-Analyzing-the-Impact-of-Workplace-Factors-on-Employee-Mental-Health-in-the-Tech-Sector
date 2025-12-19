# =============================================================================
# MATH 5200: PART 1 -  DATA MUNGING
# =============================================================================

library(reticulate)
setwd("/Users/aurora0612/Desktop/Project")

py_run_string('
import pandas as pd
import numpy as np

print("=" * 50)
print("DATA MUNGING")
print("=" * 50)

# Load data
df = pd.read_csv("mental-heath-in-tech-2016_20161114.csv")
print("Loaded:", df.shape[0], "rows")

# Target variable
df_clean = df.dropna(subset=["Do you currently have a mental health disorder?"])
df_clean["mental_health_current"] = df_clean["Do you currently have a mental health disorder?"].map({
    "Yes": 1, "No": 0, "Maybe": 0.5
})

# Clean predictors
df_clean["company_size"] = df_clean["How many employees does your company or organization have?"].map({
    "1-5": "1-25", "6-25": "1-25", "26-100": "26-100",
    "100-500": "101-500", "500-1000": "501-1000", "More than 1000": "1000+"
})

# Benefits - handle "I don\'t know" as missing
df_clean["mh_benefits"] = df_clean["Does your employer provide mental health benefits as part of healthcare coverage?"].map({
    "Yes": 1, "No": 0
})

# Remote work - map "Always" to 1, "Sometimes" to 0.5, "Never" to 0
print("Mapping remote work values...")
df_clean["remote_work"] = df_clean["Do you work remotely?"].map({
    "Always": 1, "Sometimes": 0.5, "Never": 0
})

# Tech company - already numeric, just rename
print("Tech company original values:", df_clean["Is your employer primarily a tech company/organization?"].unique())
df_clean["tech_company"] = df_clean["Is your employer primarily a tech company/organization?"]

# Support variables
support_map = {"Yes": 1, "No": 0, "Maybe": 0.5}
df_clean["supervisor_support"] = df_clean["Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?"].map(support_map)
df_clean["coworker_support"] = df_clean["Would you feel comfortable discussing a mental health disorder with your coworkers?"].map(support_map)
df_clean["fear_consequences"] = df_clean["Do you think that discussing a mental health disorder with your employer would have negative consequences?"].map(support_map)

# Data quality
df_clean = df_clean[(df_clean["What is your age?"] >= 18) & (df_clean["What is your age?"] <= 80)]
df_clean["age"] = df_clean["What is your age?"]

df_clean["gender"] = df_clean["What is your gender?"].str.lower().str.strip().map({
    "male": "Male", "m": "Male", "female": "Female", "f": "Female"
}).fillna("Other")

top_countries = df_clean["What country do you live in?"].value_counts().head(5).index
df_clean["country_group"] = df_clean["What country do you live in?"].apply(lambda x: x if x in top_countries else "Other")

# Final dataset
final_columns = ["age", "gender", "country_group", "company_size", "tech_company", 
                "remote_work", "mh_benefits", "supervisor_support", "coworker_support", 
                "fear_consequences", "mental_health_current"]

final_df = df_clean[final_columns].dropna(thresh=8)
final_df.to_csv("cleaned_mental_health_data.csv", index=False)

print("Final dataset:", final_df.shape[0], "observations")

# Verification
print("\\nVARIABLE DISTRIBUTIONS:")
print("Remote work:", final_df["remote_work"].value_counts(dropna=False).to_dict())
print("Tech company:", final_df["tech_company"].value_counts(dropna=False).to_dict())
print("MH benefits:", final_df["mh_benefits"].value_counts(dropna=False).to_dict())

print("\\nMissing values:")
print(final_df.isnull().sum())
print("Saved: cleaned_mental_health_data.csv")
')












# =============================================================================
# MATH 5200: PART 2 - DATA VIEW
# =============================================================================

library(reticulate)
setwd("/Users/aurora0612/Desktop/Project")

py_run_string('
import pandas as pd
import numpy as np

print("=" * 50)
print(" DATA VIEW")
print("=" * 50)

df = pd.read_csv("cleaned_mental_health_data.csv")
print("Dataset:", df.shape[0], "observations")

# Sample data
sample = df.head(10).copy()
def fmt(x): 
    if isinstance(x, float):
        if x == 1.0: return "Yes"
        elif x == 0.0: return "No" 
        elif x == 0.5: return "Sometimes" if "remote" not in str(x) else "Hybrid"
    return x

print("\\nSample data:")
print(sample.applymap(fmt).to_string(index=False))

# Key distributions
print("\\nKEY DISTRIBUTIONS:")

# Remote work with proper labels
remote_labels = {0.0: "Office Only", 0.5: "Hybrid", 1.0: "Fully Remote"}
print("\\nRemote Work:")
for val, count in df["remote_work"].value_counts().sort_index().items():
    label = remote_labels[val]
    pct = count/len(df)*100
    print(f"  {label}: {count} ({pct:.1f}%)")

print("\\nTech Company:", df["tech_company"].value_counts().to_dict())
print("MH Benefits:", df["mh_benefits"].value_counts(dropna=False).to_dict())

# Mental health distribution
mh_counts = df["mental_health_current"].value_counts().sort_index()
labels = ["No", "Maybe", "Yes"]
print("\\nMental Health Condition:")
for i, count in enumerate(mh_counts):
    pct = count/len(df)*100
    print(f"  {labels[i]}: {count} ({pct:.1f}%)")

print("\\nAge stats - Min:", df["age"].min(), "Max:", df["age"].max(), "Mean:", round(df["age"].mean(), 1))
print("Missing:", df.isnull().sum().to_dict())
print("Data quality issues resolved!")
')










# =============================================================================
# MATH 5200: PART 3 - EDA WITH VISUALIZATIONS
# =============================================================================

library(reticulate)
setwd("/Users/aurora0612/Desktop/Project")

py_run_string('
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for readability
plt.style.use("default")
sns.set_palette("husl")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)

df = pd.read_csv("cleaned_mental_health_data.csv")
print("Dataset:", df.shape[0], "observations")

# =============================================================================
# 1. DESCRIPTIVE STATISTICS -  TABLE
# =============================================================================

print("\\n1. DESCRIPTIVE STATISTICS")

# Clean summary table
numeric_vars = ["age", "mental_health_current", "remote_work", "mh_benefits", "supervisor_support"]
desc_stats = df[numeric_vars].describe().round(3)

# Rename for clarity
desc_stats.index = ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]
desc_stats.columns = ["Age", "MH Condition", "Remote Work", "MH Benefits", "Supervisor Support"]

print("\\nSummary Statistics:")
print("-" * 60)
print(desc_stats.to_string())
print("-" * 60)

# =============================================================================
# 2. IMPROVED VISUALIZATIONS
# =============================================================================

print("\\n2. CREATING VISUALIZATIONS")

# Larger figure with better spacing
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Mental Health in Tech: Exploratory Analysis", fontsize=16, fontweight="bold", y=0.98)

# Figure 1: Mental Health by Company Size
company_mh = df.groupby("company_size")["mental_health_current"].mean().sort_values(ascending=False)
bars1 = axes[0,0].bar(company_mh.index, company_mh.values, color=["#3498db", "#2980b9", "#1f618d", "#154360", "#1b4f72"])
axes[0,0].set_title("A. Mental Health by Company Size", fontweight="bold", fontsize=12)
axes[0,0].set_ylabel("Average Mental Health Score", fontweight="bold")
axes[0,0].tick_params(axis="x", rotation=45)
axes[0,0].grid(axis="y", alpha=0.3)

# Add clear values on bars
for i, (bar, v) in enumerate(zip(bars1, company_mh.values)):
    axes[0,0].text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", 
                   ha="center", va="bottom", fontweight="bold", fontsize=10)

# Figure 2: Benefits Impact
benefits_data = df.dropna(subset=["mh_benefits"])
benefits_yes = benefits_data[benefits_data["mh_benefits"] == 1]["mental_health_current"].mean()
benefits_no = benefits_data[benefits_data["mh_benefits"] == 0]["mental_health_current"].mean()

bars2 = axes[0,1].bar(["No Benefits", "Benefits"], [benefits_no, benefits_yes], 
                     color=["#e74c3c", "#2ecc71"])
axes[0,1].set_title("B. Mental Health by Benefits Availability", fontweight="bold", fontsize=12)
axes[0,1].set_ylabel("Average Mental Health Score", fontweight="bold")
axes[0,1].grid(axis="y", alpha=0.3)

# Add values with difference
for i, (bar, v) in enumerate(zip(bars2, [benefits_no, benefits_yes])):
    axes[0,1].text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", 
                   ha="center", va="bottom", fontweight="bold", fontsize=10)

# Add difference annotation
diff = benefits_yes - benefits_no
axes[0,1].text(0.5, max(benefits_no, benefits_yes) + 0.05, f"+{diff:.3f} difference", 
               ha="center", va="bottom", fontweight="bold", color="red", fontsize=11)

# Figure 3: Remote Work Impact
remote_mh = df.groupby("remote_work")["mental_health_current"].mean()
remote_labels = ["Office Only", "Hybrid", "Fully Remote"]
colors = ["#e67e22", "#f39c12", "#f1c40f"]  # Orange palette
bars3 = axes[1,0].bar(remote_labels, remote_mh.values, color=colors)
axes[1,0].set_title("C. Mental Health by Remote Work Status", fontweight="bold", fontsize=12)
axes[1,0].set_ylabel("Average Mental Health Score", fontweight="bold")
axes[1,0].grid(axis="y", alpha=0.3)

# Add values on bars
for i, (bar, v) in enumerate(zip(bars3, remote_mh.values)):
    axes[1,0].text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", 
                   ha="center", va="bottom", fontweight="bold", fontsize=10)

# Figure 4: Correlation Heatmap
corr_vars = ["mental_health_current", "age", "remote_work", "mh_benefits", 
             "supervisor_support", "coworker_support", "fear_consequences"]
corr_matrix = df[corr_vars].corr()

# Better labels
var_names = ["MH Condition", "Age", "Remote Work", "MH Benefits", 
             "Supervisor Support", "Coworker Support", "Fear Consequences"]

im = axes[1,1].imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
axes[1,1].set_xticks(range(len(corr_vars)))
axes[1,1].set_yticks(range(len(corr_vars)))
axes[1,1].set_xticklabels(var_names, fontsize=10, rotation=45, ha="right")
axes[1,1].set_yticklabels(var_names, fontsize=10)
axes[1,1].set_title("D. Correlation Matrix", fontweight="bold", fontsize=12)

# Add correlation values with better formatting
for i in range(len(corr_vars)):
    for j in range(len(corr_vars)):
        color = "white" if abs(corr_matrix.iloc[i, j]) > 0.5 else "black"
        weight = "bold" if abs(corr_matrix.iloc[i, j]) > 0.3 else "normal"
        axes[1,1].text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", 
                      ha="center", va="center", color=color, fontsize=9, fontweight=weight)

# Colorbar with better positioning
cbar = plt.colorbar(im, ax=axes[1,1], shrink=0.8, pad=0.02)
cbar.set_label("Correlation Coefficient", fontweight="bold")

plt.tight_layout()
plt.savefig("eda_visualizations_improved.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# =============================================================================
# 3. CLEAN KEY INSIGHTS
# =============================================================================

print("\\n3. KEY INSIGHTS")
print("-" * 50)

# Company size effect
print("\\n COMPANY SIZE EFFECT:")
best_size = company_mh.index[0]
worst_size = company_mh.index[-1]
print(f"   Highest: {best_size} companies ({company_mh[best_size]:.3f})")
print(f"   Lowest: {worst_size} companies ({company_mh[worst_size]:.3f})")
print(f"   Range: {company_mh.max() - company_mh.min():.3f}")

# Benefits impact
print("\\n BENEFITS IMPACT:")
print(f"   With benefits: {benefits_yes:.3f}")
print(f"   Without benefits: {benefits_no:.3f}")
print(f"   Difference: +{benefits_yes - benefits_no:.3f} ({(benefits_yes - benefits_no)/benefits_no*100:.1f}% higher)")

# Remote work effect
print("\\n REMOTE WORK EFFECT:")
best_remote = remote_labels[np.argmax(remote_mh.values)]
worst_remote = remote_labels[np.argmin(remote_mh.values)]
print(f"   Highest: {best_remote} ({remote_mh.max():.3f})")
print(f"   Lowest: {worst_remote} ({remote_mh.min():.3f})")

# Strong correlations
print("\\n STRONGEST CORRELATIONS:")
strong_corrs = corr_matrix.unstack().sort_values(key=abs, ascending=False)
strong_corrs = strong_corrs[strong_corrs != 1.0]
for i, (pair, corr) in enumerate(strong_corrs.head(3).items()):
    var1 = var_names[corr_vars.index(pair[0])]
    var2 = var_names[corr_vars.index(pair[1])]
    direction = "positive" if corr > 0 else "negative"
    print(f"   {var1} ↔ {var2}: {corr:.3f} ({direction})")

# Tech company effect
tech_yes = df[df["tech_company"] == 1]["mental_health_current"].mean()
tech_no = df[df["tech_company"] == 0]["mental_health_current"].mean()
print("\\n TECH VS NON-TECH:")
print(f"   Tech companies: {tech_yes:.3f}")
print(f"   Non-tech companies: {tech_no:.3f}")
print(f"   Difference: {tech_yes - tech_no:+.3f}")
')
