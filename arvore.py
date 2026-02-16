#Aqui estamos importando as bibliotecas necessárias para conseguir construir o gráfico junto com o modelo.
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

#Aqui estamos carregando a base de dados que usaremos.
data_base = pd.read_csv('dados_habilitacao.csv')

#Aqui estamos definindo as informações que serão usadas para o Machine Learning realizar a decisão.

#Aqui estamos definindo as informações que ela usará para aprender.
eixo_x = data_base.drop("pode_dirigir", axis=1)

#Aqui significa a resposta que o modelo deve tentar prever.
eixo_y = data_base["pode_dirigir"]

#Aqui estamos definindo a estrutura do modelo da árvore. Veja que ela pode se aprofundar em, no máximo, 4 nós.
model = DecisionTreeClassifier(max_depth=4)

#Aqui é onde o modelo literalmente aprende. Estamos dizendo para o modelo usar os padrões de X para acertar os padrões que se ligam com Y. É aqui onde TUDO acontece.
model.fit(eixo_x, eixo_y)


#Por final, estamos simplesmente usando a biblioteca matplotlib para construir o gráfico que representa a estrutura da árvore de decisão. 
fig, ax = plt.subplots(figsize=(12, 8))
tree_plot = plot_tree(
    model,
    feature_names=eixo_x.columns,
    class_names=["Não Pode Dirigir", "Pode Dirigir"],
    filled=True
)

#Como o resultado preve valores numéricos que representam classes, estamos substituindo esses valores para facilicar a compreensão. Veja que entender que "<= 0.5" significa "False" e "> 0.5" significa "True" torna o gráfico menos intuitivo para a visualização. Logo, alterei essas informações para "False" e "True", respectivamente.
for text in ax.texts:
    if "<= 0.5" in text.get_text():
        text.set_text(text.get_text().replace("<= 0.5", "== False"))
    if ">  0.5" in text.get_text():
        text.set_text(text.get_text().replace(">  0.5", "== True"))

#Por final, estamos gerando o gráfico na tela.
plt.show()