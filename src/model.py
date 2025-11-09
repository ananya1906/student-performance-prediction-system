import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, accuracy_score
import joblib


df = pd.read_csv("data/student_performance.csv")


# ENCODE CATEGORICAL DATA

le = LabelEncoder()
df["Extra_Activities"] = le.fit_transform(df["Extra_Activities"])
df["Parent_Education"] = le.fit_transform(df["Parent_Education"])
df["Pass_Fail"] = le.fit_transform(df["Pass_Fail"])   # Pass=1, Fail=0


# REGRESSION MODEL (Predict Final Score)

X_reg = df.drop(["Final_Score", "Pass_Fail", "Student_ID"], axis=1)
y_reg = df["Final_Score"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg = LinearRegression()
reg.fit(Xr_train, yr_train)

# Evaluate Regression
pred_reg = reg.predict(Xr_test)
print("R2 Score (Final Score Prediction):", r2_score(yr_test, pred_reg))

# SAVE MODEL
joblib.dump(reg, "reg_model.pkl")



# CLASSIFICATION MODEL (Pass/Fail)

X_clf = df.drop(["Final_Score", "Pass_Fail", "Student_ID"], axis=1)
y_clf = df["Pass_Fail"]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

clf = RandomForestClassifier()
clf.fit(Xc_train, yc_train)

# Evaluate Classification
pred_clf = clf.predict(Xc_test)
print("Accuracy (Pass/Fail Classification):", accuracy_score(yc_test, pred_clf))

# SAVE MODEL
joblib.dump(clf, "clf_model.pkl")

print("\nModels Saved Successfully!")
print("Files created: reg_model.pkl, clf_model.pkl")
