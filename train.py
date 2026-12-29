import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shutil
from preprocess import clean
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load the data
df = pd.read_csv("spam.csv", encoding="latin-1")

# 2. Clean the data
df = df[["v1", "v2"]]
df.columns = ["label", "text"]
df = df.dropna()
df = df.drop_duplicates()
df["y"] = df["label"].map({"ham": 0, "spam": 1})
print(df["label"].value_counts())

df["label"].value_counts().plot(kind="bar", title="Original dataset")
plt.savefig("classes.png")
plt.close()

# 3. Split the data
x_train, x_test, y_train, y_test = train_test_split(
    df["text"], df["y"], test_size=0.3, random_state=42, stratify=df["y"])

# 4. New spam messages from a second dataset (for the training set only)
extra = pd.read_csv("Dataset_5971.csv", encoding="latin-1")
extra = extra[extra["LABEL"].str.lower() != "ham"]      # keep spam and smishing

def key(texts):     # letters only, to find the same message written differently
    return texts.str.lower().str.replace("[^a-z]", "", regex=True)

extra = extra[~key(extra["TEXT"]).isin(key(df["text"]))]   # not already in our data
extra = extra[~key(extra["TEXT"]).duplicated()]
print("New spam messages:", len(extra))

x_train_new = pd.concat([x_train, extra["TEXT"]])
y_train_new = pd.concat([y_train, pd.Series(1, index=extra.index)])

# 5. Choose C and gamma for RBF (cross-validation on training data only)
search = GridSearchCV(
    make_pipeline(TfidfVectorizer(), SVC(kernel="rbf")),
    {"svc__C": [1, 10], "svc__gamma": ["scale", 0.1, 1]},
    scoring="f1", cv=5)
search.fit(x_train, y_train)
print("Best parameters:", search.best_params_)

search_clean = GridSearchCV(
    make_pipeline(TfidfVectorizer(preprocessor=clean), SVC(kernel="rbf")),
    search.param_grid, scoring="f1", cv=5)
search_clean.fit(x_train, y_train)
print("Best parameters with cleaning:", search_clean.best_params_)

models = {
    "linear": SVC(kernel="linear"),
    "rbf": SVC(kernel="rbf"),             # default gamma="scale"
    "rbf tuned": SVC(kernel="rbf", C=search.best_params_["svc__C"],
                     gamma=search.best_params_["svc__gamma"]),
}

# 6. Train and evaluate
datasets = {"Original": (x_train, y_train, None),
            "Modified": (x_train_new, y_train_new, None),
            "Cleaned": (x_train_new, y_train_new, clean)}     # added spam + cleaning
results = {}
saved = {}

for data_name, (x, y, prep) in datasets.items():
    if prep:    # tuned RBF uses the parameters found on cleaned text
        models["rbf tuned"] = SVC(kernel="rbf", C=search_clean.best_params_["svc__C"],
                                  gamma=search_clean.best_params_["svc__gamma"])
    vectorizer = TfidfVectorizer(preprocessor=prep)
    x_vec = vectorizer.fit_transform(x)
    x_test_vec = vectorizer.transform(x_test)

    for model_name, model in models.items():
        model = clone(model)        # a fresh copy for each dataset
        model.fit(x_vec, y)
        y_pred = model.predict(x_test_vec)
        name = data_name + " " + model_name

        # Manual evaluation (rows = predicted, columns = actual)
        TP = np.sum((y_test == 1) & (y_pred == 1))
        FP = np.sum((y_test == 0) & (y_pred == 1))
        FN = np.sum((y_test == 1) & (y_pred == 0))
        TN = np.sum((y_test == 0) & (y_pred == 0))
        accuracy = (TP + TN) / (TP + FP + FN + TN)
        precision = TP / (TP + FP)
        recall = TP / (TP + FN)
        f1 = 2 * precision * recall / (precision + recall)

        print("\n=====", name, "=====")
        print("Manual matrix:\n", np.array([[TP, FP], [FN, TN]]))
        print("Manual :", round(accuracy, 4), round(precision, 4), round(recall, 4), round(f1, 4))

        # scikit-learn evaluation (.T because sklearn puts actual in rows)
        cm = confusion_matrix(y_test, y_pred, labels=[1, 0]).T
        scores = [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred),
                  recall_score(y_test, y_pred), f1_score(y_test, y_pred)]
        print("sklearn matrix:\n", cm)
        print("sklearn:", [round(float(s), 4) for s in scores])
        results[name] = scores

        plt.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                plt.text(j, i, cm[i, j], ha="center", color="red")
        plt.xticks([0, 1], ["spam", "ham"])
        plt.yticks([0, 1], ["spam", "ham"])
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(name)
        plt.savefig("cm_" + name.replace(" ", "_") + ".png")
        plt.close()

        saved[name] = (vectorizer, model)

# 7. Compare all results
table = pd.DataFrame(results, index=["Accuracy", "Precision", "Recall", "F1"])
print("\n", table.round(4))
table.plot(kind="bar", ylim=(0.8, 1.01), rot=0, figsize=(15, 6), title="Original vs modified vs cleaned")
plt.savefig("comparison.png", bbox_inches="tight")

# 8. Save the numbers shown on the report page
counts = df["label"].value_counts()
# models are saved from best to worst F1, so the app lists them in that order
order = table.loc["F1"].sort_values(ascending=False, kind="stable").index
joblib.dump({name: saved[name] for name in order}, "models.joblib")

best = table.loc["F1"].idxmax()
shutil.copy("cm_" + best.replace(" ", "_") + ".png", "best.png")

with open("summary.html", "w") as f:
    f.write(f"<p><b>Best model by F1: {best}</b> (F1 {table[best]['F1']*100:.2f}%, "
            f"precision {table[best]['Precision']*100:.2f}%, recall {table[best]['Recall']*100:.2f}%).</p>")
    f.write(f"<p>Messages after cleaning: {len(df)} ({counts['ham']} ham, {counts['spam']} spam). "
            f"Test set: {len(x_test)} messages. New spam added to training: {len(extra)}. "
            f"Best RBF parameters: C={search.best_params_['svc__C']}, "
            f"gamma={search.best_params_['svc__gamma']}; with cleaning: "
            f"C={search_clean.best_params_['svc__C']}, gamma={search_clean.best_params_['svc__gamma']}.</p>")
    f.write((table.T * 100).round(2).to_html())

    # cross-validation scores of every (C, gamma) pair
    for title, s in [("without cleaning", search), ("with cleaning", search_clean)]:
        grid = pd.DataFrame(s.cv_results_)[["param_svc__C", "param_svc__gamma", "mean_test_score"]]
        grid.columns = ["C", "gamma", "Mean F1 over 5 folds"]
        f.write(f"<h3>Grid search {title}</h3>" + grid.round(4).to_html(index=False))