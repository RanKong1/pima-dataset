import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# load csv
df = pd.read_csv("ITECH5207_diabetes.csv")

# step 3: median imputation
for c in ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]:
    med = df.loc[df[c] != 0, c].median()
    df[c] = df[c].replace(0, med)


# Define age groups: 21–30, 31–40, 41–50, 51–60, 61+
bins   = [20, 30, 40, 50, 60, np.inf]
labels = ["21–30", "31–40", "41–50", "51–60", "61+"]
df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)

# Average BMI for diabetic vs non-diabetic + patient count
summary = (df.groupby("AgeGroup")
             .agg(
                 Avg_BMI_NonDiabetic=("BMI", lambda x: x[df.loc[x.index,"Outcome"]==0].mean()),
                 Avg_BMI_Diabetic=("BMI", lambda x: x[df.loc[x.index,"Outcome"]==1].mean()),
                 Patient_Count=("BMI","size")
             ))

print(summary)

# Optional: bar chart of average BMI
summary[["Avg_BMI_NonDiabetic","Avg_BMI_Diabetic"]].plot(kind="bar", figsize=(8,5))
plt.ylabel("Average BMI")
plt.title("Average BMI by Age Group and Diabetes Status")
plt.tight_layout()
plt.savefig("task1_q4_additional_task.png", dpi=180)
plt.show()
