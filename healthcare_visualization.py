"""
Healthcare data visualization: builds charts and a PDF report.
Input : cleaned_healthcare_patients.csv (or healthcare_patients_v2.csv)
Output: charts/*.png and Healthcare_Visual_Report.pdf
Requires: pandas, matplotlib, seaborn, reportlab
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                PageBreak, Table, TableStyle)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

INPUT = "cleaned_healthcare_patients.csv"
OUT = "charts"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.0)

# 1. Import cleaned dataset
df = pd.read_csv(INPUT)
df["Readmitted"] = (df["Readmitted30Days"] == "Yes").astype(int)
df["FollowUp"] = (df["FollowUpBooked"] == "Yes").astype(int)
n = len(df)

# 2. Age distribution histograms by diagnosis
diag_order = sorted(df["Diagnosis"].unique())
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
pal = sns.color_palette("deep", len(diag_order))
for ax, d, c in zip(axes.ravel(), diag_order, pal):
    sub = df[df["Diagnosis"] == d]
    ax.hist(sub["Age"], bins=range(15, 95, 5), color=c, edgecolor="white")
    ax.axvline(sub["Age"].mean(), color="black", ls="--", lw=1)
    ax.set_title(f"{d} (n={len(sub)}, mean {sub['Age'].mean():.1f})", fontsize=10)
    ax.set_xlabel("Age (years)"); ax.set_ylabel("Patients")
axes.ravel()[-1].axis("off")
fig.suptitle("Age Distribution by Diagnosis (dashed line = mean age)", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/1_age_by_diagnosis.png", dpi=150); plt.close()

# Overall demographics: gender and diagnosis counts
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
g = df["Gender"].value_counts()
axes[0].bar(g.index, g.values, color=sns.color_palette("deep", 3))
for i, v in enumerate(g.values): axes[0].text(i, v + 4, str(v), ha="center")
axes[0].set_title("Patients by Gender"); axes[0].set_ylabel("Patients")
dg = df["Diagnosis"].value_counts()
axes[1].barh(dg.index[::-1], dg.values[::-1], color=sns.color_palette("deep", 5)[::-1])
for i, v in enumerate(dg.values[::-1]): axes[1].text(v + 2, i, str(v), va="center")
axes[1].set_title("Disease Distribution"); axes[1].set_xlabel("Patients")
fig.tight_layout(); fig.savefig(f"{OUT}/2_demographics_diagnosis.png", dpi=150); plt.close()

# 3. Treatment outcomes by gender
rate = (df.groupby(["PrimaryMedication", "Gender"])["Readmitted"].mean() * 100).unstack()
fig, ax = plt.subplots(figsize=(10, 5))
rate.plot(kind="bar", ax=ax, width=0.8, color=sns.color_palette("deep", 3), edgecolor="white")
ax.set_ylabel("30-day readmission rate (%)"); ax.set_xlabel("Primary medication")
ax.set_title("30-Day Readmission Rate by Primary Medication and Gender")
plt.setp(ax.get_xticklabels(), rotation=0)
ax.legend(title="Gender")
fig.tight_layout(); fig.savefig(f"{OUT}/3_readmission_by_medication_gender.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
for ax, col, title in zip(axes, ["Gender", "DischargeDisposition", "FollowUpBooked"],
                          ["Gender", "Discharge disposition", "Follow-up booked"]):
    r = df.groupby(col)["Readmitted"].mean() * 100
    ax.bar(r.index, r.values, color=sns.color_palette("deep", len(r)))
    for i, v in enumerate(r.values): ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_title(title); ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=15)
axes[0].set_ylabel("30-day readmission rate (%)")
fig.suptitle("30-Day Readmission Rate by Patient and Care Factors", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUT}/4_readmission_by_factors.png", dpi=150); plt.close()

pr = df.groupby("PriorAdmissions12M")["Readmitted"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(pr.index, pr.values, marker="o", color="#C44E52")
for x, y in pr.items(): ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", fontsize=9)
ax.set_xlabel("Admissions in previous 12 months"); ax.set_ylabel("30-day readmission rate (%)")
ax.set_title("Readmission Rate Rises with Prior Admissions"); ax.set_ylim(0, 60)
fig.tight_layout(); fig.savefig(f"{OUT}/5_readmission_by_prior_admissions.png", dpi=150); plt.close()

# 4. Correlation heatmap
cols = ["Age", "ComorbidityCount", "PriorAdmissions12M", "LengthOfStayDays", "FollowUp", "Readmitted"]
labels = ["Age", "Comorbidities", "Prior admissions", "Length of stay", "Follow-up booked", "Readmitted 30d"]
corr = df[cols].corr()
corr.index = labels; corr.columns = labels
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True,
            linewidths=0.5, ax=ax, cbar_kws={"label": "Pearson correlation"})
ax.set_title("Correlation Between Clinical Variables")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout(); fig.savefig(f"{OUT}/6_correlation_heatmap.png", dpi=150); plt.close()

# 5. Assemble PDF report
ss = getSampleStyleSheet()
T = ParagraphStyle("T", parent=ss["Title"], fontSize=24, spaceAfter=6)
H = ParagraphStyle("H", parent=ss["Heading2"], spaceBefore=6, spaceAfter=6)
N = ParagraphStyle("N", parent=ss["Normal"], fontSize=10.5, leading=15, spaceAfter=6)
SM = ParagraphStyle("SM", parent=N, fontSize=9, textColor=colors.HexColor("#555555"))
doc = SimpleDocTemplate("Healthcare_Visual_Report.pdf", pagesize=letter,
                        leftMargin=50, rightMargin=50, topMargin=50, bottomMargin=50,
                        title="Healthcare Data Visualization Report")
W = 510
def img(name, ratio):
    return Image(f"{OUT}/{name}", width=W, height=W * ratio)

readm = df["Readmitted"].mean() * 100
by_med = df.groupby("PrimaryMedication")["Readmitted"].mean() * 100
s = [Paragraph("Healthcare Data Visualization Report", T),
     Paragraph("Patient demographics, disease distribution and treatment outcomes", ss["Heading3"]),
     Spacer(1, 8),
     Paragraph(f"<b>Dataset:</b> {n} synthetic patient records, 11 variables, no missing values or duplicates. "
               "The dataset has no blood pressure, dosage or date of birth fields, so none are shown.", N),
     Paragraph("<b>Outcome definition:</b> 'Treatment outcome' is measured as 30-day readmission "
               "(Readmitted30Days), the only outcome variable in the data. 'Primary treatment' is PrimaryMedication.", N),
     Paragraph("Key findings", H)]
bul = [
    f"Mean patient age is {df['Age'].mean():.1f} years (range {df['Age'].min()}-{df['Age'].max()}). Age profiles are similar across diagnoses; mean age is lowest for Asthma ({df[df.Diagnosis=='Asthma'].Age.mean():.1f}) and highest for Type 2 Diabetes ({df[df.Diagnosis=='Type 2 Diabetes'].Age.mean():.1f}).",
    f"Diagnoses are evenly spread (18-22% each). Overall 30-day readmission is {readm:.1f}%.",
    f"Readmission varies by medication: Tiotropium ({by_med['Tiotropium']:.1f}%) and Furosemide ({by_med['Furosemide']:.1f}%) are highest; Metformin is lowest ({by_med['Metformin']:.1f}%).",
    "Prior admissions show the strongest link to readmission: 14% with 0-1 prior admissions rising to 48% with 5 (correlation 0.29).",
    "Patients discharged Home were readmitted more often (37.2%) than those discharged to Home Care (25.5%) or Rehabilitation (24.9%).",
    "Age, comorbidity count and follow-up booking show almost no correlation with readmission.",
]
for b in bul: s.append(Paragraph(b, N, bulletText="\u2022"))
s.append(Paragraph("Figures use observational, synthetic data. Correlation does not imply causation.", SM))
s += [PageBreak(), Paragraph("1. Age distribution by diagnosis", H), img("1_age_by_diagnosis.png", 6.5/11),
      Paragraph("Each panel shows the age histogram (5-year bins) for one diagnosis. All five conditions span adult ages 18-88 with broadly similar shapes.", N),
      Paragraph("2. Demographics and disease distribution", H), img("2_demographics_diagnosis.png", 4/11),
      Paragraph("The cohort is balanced by gender (Male 207, Female 207, Non-binary 186) and diagnosis (Type 2 Diabetes is most common at 129, COPD least at 109).", N),
      PageBreak(), Paragraph("3. Treatment outcomes by gender", H),
      img("3_readmission_by_medication_gender.png", 5/10),
      Paragraph("Readmission rate for each primary medication, split by gender. Subgroups are small (roughly 20-50 patients each), so differences between genders should be read with caution.", N),
      Paragraph("4. Readmission by patient and care factors", H), img("4_readmission_by_factors.png", 4/11),
      Paragraph("Readmission is highest for patients discharged Home. Booking a follow-up is associated with only a small difference (28.1% vs 31.3%).", N),
      PageBreak(), Paragraph("5. Prior admissions and readmission", H), img("5_readmission_by_prior_admissions.png", 4/8),
      Paragraph("Readmission risk climbs steadily with prior admissions, from about 14% for 0-1 to 48% for 5.", N),
      Paragraph("6. Correlation heatmap", H),
      Table([[Image(f"{OUT}/6_correlation_heatmap.png", width=370, height=370*6/7.5)]], colWidths=[W]),
      Paragraph("Pearson correlations between numeric variables and the binary indicators for follow-up and readmission. "
                "Prior admissions (0.29) and length of stay (0.13) are the only variables meaningfully related to readmission.", N)]
doc.build(s)
print("Saved Healthcare_Visual_Report.pdf and charts/")
