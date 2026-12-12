import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv('titanic.csv')
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
base = ['Pclass','Sex','Age','Fare','SibSp']
X, y = df[base + ['FamilySize']], df['Survived']
A, B, u, v = train_test_split(X, y, test_size=.2,
    random_state=42, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
def build(extra=False):
    nums = ['Age','Fare','SibSp'] + (['FamilySize'] if extra else [])
    num = Pipeline([('impute',SimpleImputer(strategy='median')),
                    ('scale',StandardScaler())])
    cat = Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                    ('encode',OneHotEncoder(handle_unknown='ignore'))])
    prep = ColumnTransformer([('num',num,nums),
                              ('cat',cat,['Pclass','Sex'])])
    return Pipeline([('prep',prep),('model',RandomForestClassifier(
        n_estimators=100,random_state=42))])

grid = {'model__max_depth':[4,6,10,None],
        'model__min_samples_leaf':[1,3,5]}
original = build()
cv0 = cross_val_score(original,A,u,cv=cv).mean()
original.fit(A,u)
tuned = GridSearchCV(build(),grid,cv=cv,scoring='accuracy',n_jobs=2)
tuned.fit(A,u)
family = GridSearchCV(build(True),grid,cv=cv,scoring='accuracy',n_jobs=2)
family.fit(A,u)
models = [original,tuned.best_estimator_,family.best_estimator_]
cv_scores = [cv0,tuned.best_score_,family.best_score_]
names = ['Baseline','Tuned','Tuned + FamilySize']
best = max(range(3),key=lambda i:cv_scores[i])
rows = []
for name, model, score in zip(names,models,cv_scores):
    p = model.predict(B)
    rows.append([name,score,accuracy_score(v,p),precision_score(v,p),
                 recall_score(v,p),f1_score(v,p)])
results = pd.DataFrame(rows,columns=['Model','CV','Accuracy','Precision','Recall','F1'])
print(results.round(4).to_string(index=False))
print('Tuned settings:',tuned.best_params_)
print('Family settings:',family.best_params_)
print('Selected by CV:',names[best])
final = models[best]
importance = pd.Series(final['model'].feature_importances_,
    index=final['prep'].get_feature_names_out()).sort_values()
importance.plot.barh(figsize=(7,3.4),color='#287c91')
plt.xlabel('Impurity-based importance'); plt.title('Selected model feature importance')
plt.tight_layout(); plt.savefig('importance.png',dpi=160); plt.show()
