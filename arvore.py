import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt




data_base = pd.read_csv('dados_habilitacao.csv')

eixo_x = data_base.drop("pode_dirigir", axis=1)
eixo_y = data_base["pode_dirigir"]

model = DecisionTreeClassifier(max_depth=4)
model.fit(eixo_x, eixo_y)

plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=eixo_x.columns, class_names=['Não Pode Dirigir', 'Pode Dirigir'], filled=True)
plt.show()