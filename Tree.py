import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

train_path = r"C:\Users\92079\Desktop\titanic\train.csv"#规定路径
test_path = r"C:\Users\92079\Desktop\titanic\test.csv"
out_dir = os.getcwd()
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(train_path)#读取数据

plt.figure(figsize=(6,3))
plt.hist(df["Age"].dropna(), bins=20)
plt.title("Age distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("age_dist.png")
plt.close()#绘制年龄分布图

sex_rates = df.groupby("Sex")["Survived"].mean().reindex(["male","female"])
plt.figure(figsize=(4,3))
plt.bar(sex_rates.index.astype(str), sex_rates.values)
plt.title("Survive rate by Sex")
plt.ylabel("Survive Rate")
plt.tight_layout()
plt.savefig("surv_by_sex.png")
plt.close()#绘制性别生存率对比图

#制作训练函数
def preprocess_train(data: pd.DataFrame):
    data = data.copy()#制作数据副本

    if "Sex" in data.columns:
        data["Sex"] = data["Sex"].map({"male":1, "female":0})#对Sex进行one—hot编码

    if "Age" in data.columns:
        age_median = data["Age"].median()
        data["Age"] = data["Age"].fillna(age_median)#把Age中的缺失值使用中位数代替,并且方便预测时再次使用

    Embarked_fill = None
    if "Embarked" in data.columns:
        modes = data["Embarked"].mode()
        Embarked_fill = modes.iloc[0] if len(modes) > 0 else "S"
        data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0]) #对Embarked中的缺失值使用众数替代，若有多个众数，则选择第一个

    rare_titles, title_dummy_cols = [], []
    if "Name" in data.columns:
        data["Title"] = data["Name"].str.extract(r",\s*([^\.]+)\.")[0]#捕获称谓
        data["Title"] = data["Title"].replace({"Mlle":"Miss","Ms":"Miss","Mme":"Mrs"})#把英语和法语合并，稳定模型
        title_counts = data["Title"].value_counts(dropna=True)
        rare_titles = title_counts[title_counts < 10].index.tolist()
        data["Title"] = data["Title"].fillna("Rare").apply(lambda x: "Rare" if x in rare_titles else x)#把稀有前缀直接干成Rare，减少过拟合
        data = pd.get_dummies(data, columns=["Title"], prefix="Title", drop_first=True)#进行one-hot操作
        title_dummy_cols = [c for c in data.columns if c.startswith("Title_")]

    if ("SibSp" in data.columns) and ("Parch" in data.columns):
        data["Sibsp_Missing"] = data["SibSp"].isnull().astype(int)
        data["Parch_Missing"] = data["Parch"].isnull().astype(int)
        data["FamilySize"] = data["SibSp"].fillna(0) + data["Parch"].fillna(0) + 1 ###
        data["Alone"] = (data["FamilySize"] == 1).astype(int)

    rare_decks, deck_dummy_cols  = [], []
    if "Cabin" in data.columns:
        data["HasCabin"] = data["Cabin"].notna().astype(int)
        data["CabinDeck"] = data["Cabin"].str[0].fillna("M")
        deck_counts = data["CabinDeck"].value_counts()
        rare_decks = deck_counts[deck_counts < 10].index.tolist()
        data["CabinDeck"] = data["CabinDeck"].apply(lambda x: "Rare" if x in rare_decks else x)
        data = pd.get_dummies(data, columns=["CabinDeck"], prefix="CabinDeck", drop_first=True)
        deck_dummy_cols = [c for c in data.columns if c.startswith("CabinDeck_")]

    emb_dummy_cols = []

    if "Embarked" in data.columns:
        data = pd.get_dummies(data, columns=["Embarked"], prefix="Emb", drop_first=True)
        emb_dummy_cols = [c for c in data.columns if c.startswith("Emb_")]
    
    meta = {
        "age_median": age_median,
        "embarked_fill": Embarked_fill,
        "rare_titles": rare_titles,
        "rare_decks": rare_decks,
        "title_dummy_prefix": "Title",
        "deck_dummy_prefix": "CabinDeck",
        "emb_dummy_prefix": "Emb",
        "title_dummy_cols": title_dummy_cols,   
        "deck_dummy_cols": deck_dummy_cols,     
        "emb_dummy_cols": emb_dummy_cols
    }
    return data, meta

data_proc, meta = preprocess_train(df)

drop_cols = [c for c in ["PassengerId","Ticket","Name","Cabin"] if c in data_proc.columns]
X = data_proc.drop(columns=drop_cols + ["Survived"], errors="ignore")
y = data_proc["Survived"]

feature_columns = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42,stratify=y)
clf = DecisionTreeClassifier(criterion="gini",max_depth=3,min_samples_leaf=5, random_state=42)#参数调一下
clf.fit(X_train,y_train)

y_pred = clf.predict(X_test)
print("\nAccuracy:",accuracy_score(y_test,y_pred))
print("\nClassification Report: \n",classification_report(y_test, y_pred,digits=3))
print("\nConfusion matrix: \n",confusion_matrix(y_test, y_pred))
rules_text = export_text(clf, feature_names=list(X.columns))
print(rules_text)

plt.figure(figsize=(12,8))
plot_tree(clf, feature_names=list(X_train.columns), class_names=["died","survived"], filled=False, rounded=True)
plt.savefig(os.path.join(out_dir,"titanic_tree.png"), bbox_inches="tight")###unfinished
plt.close()

joblib.dump(clf, os.path.join(out_dir, "dtree_clf.pkl"))
joblib.dump({
    "meta": meta,
    "feature_columns": feature_columns,
    "drop_cols": drop_cols
    }, os.path.join(out_dir, "preproc_meta.pkl"))


def preprocess_predict(data: pd.DataFrame, meta: dict):
    data = data.copy()
    if "Sex" in data.columns:
        data["Sex"] = data["Sex"].map({"male":1, "female":0})
    if "Age" in data.columns:
        data["Age"] = data["Age"].fillna(meta["age_median"])
    if "Embarked" in data.columns:
        data["Embarked"] = data["Embarked"].fillna(meta["embarked_fill"])
    if "Name" in data.columns:
        data["Title"] = data["Name"].str.extract(r",\s*([^\.]+)\.")[0]
        data["Title"] = data["Title"].replace({"Mlle":"Miss","Ms":"Miss","Mme":"Mrs"})
        data["Title"] = data["Title"].fillna("Rare").apply(
            lambda x: "Rare" if x in meta.get("rare_titles", []) else x
        )
        data = pd.get_dummies(data, columns=["Title"], prefix=meta.get("title_dummy_prefix","Title"), drop_first=True)
    if ("SibSp" in data.columns) and ("Parch" in data.columns):
        data["Sibsp_Missing"] = data["SibSp"].isnull().astype(int)
        data["Parch_Missing"] = data["Parch"].isnull().astype(int)
        data["FamilySize"] = data["Parch"].fillna(0) + data["SibSp"].fillna(0) + 1
        data["Alone"] = (data["FamilySize"] == 1).astype(int)
    if "Cabin" in data.columns:
        data["HasCabin"] = data["Cabin"].notna().astype(int)
        data["CabinDeck"] = data["Cabin"].str[0].fillna("M")
        data["CabinDeck"] = data["CabinDeck"].apply(
            lambda x: "Rare" if x in meta.get("rare_decks", []) else x
        )
        data = pd.get_dummies(data, columns=["CabinDeck"], prefix=meta.get("deck_dummy_prefix", "CabinDeck"), drop_first=True)
    if "Embarked" in data.columns:
        data = pd.get_dummies(data=data, columns=["Embarked"], prefix=meta.get("emb_dummy_prefix", "Emb"), drop_first=True)

    return data
    

clf_loaded = joblib.load(os.path.join(out_dir, "dtree_clf.pkl"))
saved = joblib.load(os.path.join(out_dir, "preproc_meta.pkl"))
meta2 = saved["meta"]
feature_columns2 = saved["feature_columns"]
drop_cols2 = saved["drop_cols"]

df_new = pd.read_csv(test_path)
data_new_proc = preprocess_predict(df_new, meta2)

X_new = data_new_proc.drop(columns=drop_cols2,errors="ignore")
X_new = X_new.reindex(columns=feature_columns2, fill_value=0)

y_new_pred = clf_loaded.predict(X_new)
y_new_prob = clf_loaded.predict_proba(X_new)[:, 1] if hasattr(clf_loaded, "predict_proba") else None

out = df_new.copy()
out["Pred_Survived"] = y_new_pred

if y_new_prob is not None:
    out["Prob_Survived"] = y_new_prob
out_path = os.path.join(out_dir, "titanic_test_prediction_final.csv")
out.to_csv(out_path, index=False)

Submision = pd.DataFrame({
    "PassengerId": df_new["PassengerId"],
    "Survived": y_new_pred.astype(int)
})
Submision.to_csv("Submision.csv", index=False)












