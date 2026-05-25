import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# data from DILG 2023 SGLG awardees list + BLGF income class records
csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sglg_2023.csv")

features = ["lgu_type", "region", "income_class", "consecutive_wins"]

rows, names = [], []
with open(csv_path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("lgu_name"):
            continue
        parts = line.split(",")
        names.append(parts[0].strip())
        lgu_type, region, income_class, wins, label = parts[1:]
        rows.append([int(lgu_type), int(region), int(income_class), int(wins), int(label)])

data = np.array(rows)
X = data[:, :4]
y = data[:, 4]

print(f"loaded {len(y)} LGUs — {int(y.sum())} awardees, {int((1-y).sum())} non-awardees\n")

X_train, X_test, y_train, y_test, names_train, names_test = train_test_split(
    X, y, names, test_size=0.25, random_state=42, stratify=y
)

clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=42)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
print(f"accuracy: {accuracy_score(y_test, preds):.0%}")
print(classification_report(y_test, preds, target_names=["Not Awarded", "SGLG Awardee"]))

print("tree rules:")
print(export_text(clf, feature_names=features))

print("feature importance:")
for score, feat in sorted(zip(clf.feature_importances_, features), reverse=True):
    print(f"  {feat:<20} {score:.3f}  {'█' * int(score * 40)}")

print("\nmisclassified:")
wrong = [(n, int(t), int(p)) for n, t, p in zip(names_test, y_test, preds) if t != p]
if wrong:
    for n, t, p in wrong:
        print(f"  {n} — true: {t}, pred: {p}")
else:
    print("  none")

# try predicting a new LGU
# lgu_type: 0=province 1=city 2=municipality
# income_class: 0=special 1=1st ... 6=6th
# consecutive_wins: how many years in a row they've won SGLG
sample = np.array([[2, 15, 3, 0]])  # municipality, region XII, 3rd class, 0 wins
prob = clf.predict_proba(sample)[0]
result = clf.predict(sample)[0]
print(f"\nsample prediction: {'SGLG Awardee' if result else 'Not Awarded'} ({max(prob):.0%} confidence)")
