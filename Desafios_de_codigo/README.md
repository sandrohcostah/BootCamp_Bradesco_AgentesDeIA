## Primeiros passos
- Dúvidas sobre versões das bibiliotecas use `requeriments.txt`
- Importar as bibiliotecas.
- Carregar os dados do csv dentro da variável `df` usando o read_csv do pandas.
- Usei o `.shape` pra me mostrar o tamanho real do dataset (quantas linhas e colunas tem).
- Depois o `.head` pra me mostrar uma prévia dos dados.
- O `.value_counts(normalize=True)` mostra a proporção de cada tipo de dado da coluna Class.
## Preparando o modelo
- Usado o `.log1p` para evitar problemas com log(0).
- `StandardScaler` Padronizando a coluna Amount_log para ter média 0 e desvio padrão 1, ajudando os valores a ficarem mais próximos uns dos outros e evitando que valores muito altos influenciem o modelo (Ele tire os outliers).
- Removido a coluna Class do conjunto de dados, e joguei em um novo dataset, chamado `x` pois ela é a variável alvo que queremos prever:
```python
x = df.drop("Class", axis=1)
```
- Criei um novo dataset `y` com a coluna Class, que seria a `target`.
---
## Dividindo os dados em conjuntos de treinamento:
```python
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
```
- `test_size=0.3` significa que 30% dos dados serão usados para teste e 70% para treinamento.
- `random_state=42` garante que essa divisão seja reproduzível, ou seja, sempre que o código for executado, a mesma divisão será obtida.
## Avaliação:
- `max_iter=1000` define o número máximo de iterações para o algoritmo de otimização, garantindo que ele tenha tempo suficiente para convergir, especialmente em conjuntos de dados grandes ou complexos.
```python
model = LogisticRegression(max_iter=1000)
```
- `.fit(x_train, y_train)` Treina o modelo de regressão logística usando os dados de treinamento (x_train e y_train). O modelo aprende a relação entre as features e a variável alvo.
- `.predict(x_test)` Faz previsões usando o modelo treinado nos dados de teste (x_test). As previsões são armazenadas na variável y_pred.
- O `classification_report` fornece métricas de avaliação do modelo, como precisão, recall e F1-score, para cada classe (0 e 1). Essas métricas ajudam a entender o desempenho do modelo na detecção de transações fraudulentas (classe 1) em comparação com transações legítimas (classe 0).
- Retorno:

| |precision|recall|f1-score|support|
|---|---|---|---|---|
|0|1.00|1.00|1.00|85307|
|1|0.87|0.66|0.75|136|
|accuracy| | |1.00|85443
|macro avg|0.94|0.83|0.88|85443|
|weighted avg|1.00|1.00|1.00|85443|
- `precision` = Verdadeiros Positivos / (Verdadeiros Positivos + Falsos Positivos) - Mede a proporção de transações classificadas como fraudulentas que são realmente fraudulentas.
- `recall` = Verdadeiros Positivos / (Verdadeiros Positivos + Falsos Negativos) - Mede a proporção de transações fraudulentas que foram corretamente identificadas pelo modelo.
- `F1-score` = 2 * (precision * recall) / (precision + recall) - É a média harmônica entre precisão e recall, fornecendo uma métrica única que considera ambos os aspectos.
- `support` representa a quantidade real de registros de cada classe do conjunto de testes (Existem 85307 registros reais na classe 0 e 136 na classe 1)
- A `accuracy` representa a proporção de previsões corretas considerando todas as classes.
- `Macro Avg` significa média simples das métricas entre as classes.
- `Weighted Avg` significa média ponderada. Diferente da Macro Avg, essa média considera a quantidade de registros de cada classe.

Calculando a `curva ROC` e a `AUC (Área sob a curva)` para avaliar o desempenho do modelo de classificação.
- A ``curva ROC`` mostra a relação entre a taxa de verdadeiros positivos (sensibilidade) e a taxa de falsos positivos, enquanto a AUC fornece uma medida agregada da performance do modelo em todos os limiares de classificação.
- Quanto mais a curva se aproxima do canto superior esquerdo, melhor é o modelo (Alto recall e baixo erro)
- Se a curva for uma curva reta diagonal, o modelo é aleatório (Não tem capacidade de distinguir fraude e não fraude)
![alt text](./imgs/curvaROC.png)

Calculando os valores da `curva de precisão-retorno`, incluindo a precisão (precision), o retorno (recall) e os limiares de decisão (_). - A função precision_recall_curve retorna esses valores para diferentes pontos da curva, permitindo avaliar o desempenho do modelo em termos de precisão e recall.
- Eixo horizontal é o recall (retorno), ou seja, quantas fraudes o modelo consegue identificar
- Eixo vertical é a precisão entre as transações eidentificadas como frande, quantas realmente são fraude
![alt text](./imgs/curvaPrecisao.png)
## Balanceamento de dados
- `Undersampling`: Técnica `reduz o número de exemplos` da classe majoritária (não fraude) para equilibrar o conjunto de dados e melhorar o desempenho do modelo em detectar fraudes.
```python
fraude = df[df["Class"] == 1] # Selecionando apenas as transações fraudulentas (classe 1) do conjunto de dados original.
normais = df[df["Class"] == 0].sample(n=len(fraude), random_state=42) # Selecionando aleatoriamente um número igual de transações não fraudulentas (classe 0) para equilibrar o conjunto de dados. O parâmetro random_state garante que a amostragem seja reproduzível.
df_under = pd.concat([fraude, normais]) # Combinando os conjuntos de dados de transações fraudulentas e não fraudulentas para criar um conjunto de dados equilibrado.
```
- `Oversampling`: É uma técnica usada para lidar com conjuntos de dados desbalanceados, onde a classe minoritária (neste caso, transações fraudulentas) `é aumentada artificialmente` para equilibrar o conjunto de dados. Isso ajuda a melhorar o desempenho do modelo de aprendizado de máquina, permitindo que ele aprenda melhor as características da classe minoritária.
```python
smote = SMOTE(random_state=42) # Criando uma instância do SMOTE (Synthetic Minority Over-sampling Technique) para gerar amostras sintéticas da classe minoritária (fraude) e equilibrar o conjunto de dados.
x_res, y_res = smote.fit_resample(x, y) # Aplicando o SMOTE aos dados originais (x e y) para gerar um novo conjunto de dados equilibrado (x_res e y_res), onde a classe minoritária é aumentada com amostras sintéticas.
```
## Random Forest Classifier
- É um algoritmo de aprendizado de máquina supervisionado amplamente utilizado para tarefas de classificação e regressão.
- Ele combina múltiplas árvores de decisão para melhorar a precisão e reduzir o risco de overfitting.
- ``n_estimators=50``: Cria uma instância do Random Forest Classifier com 50 árvores.
- ``max_depth=10``: Limita a profundidade máxima das árvores para evitar overfitting e melhorar a generalização do modelo.
- ``class_weight='balanced'``: Ajusta os pesos das classes para lidar com o desequilíbrio de classes, dando mais importância à classe minoritária (fraude) durante o treinamento.
- ``n_jobs=-1``: Utiliza todos os núcleos de processamento disponíveis para acelerar o treinamento do modelo.
- ``random_state=42``: Garantindo que os resultados do modelo sejam reproduzíveis, ou seja, sempre que o código for executado, o mesmo modelo será obtido.

| |precision|recall|f1-score|
|---|---|---|---|
|0|1.00|1.00|1.00|
|1|0.87|0.89|0.81|
|accuracy| | |1.00|
|macro avg|0.87|0.94|0.90|
|weighted avg|1.00|1.00|1.00|

## Pipeline
- Os dados passam automaticamente pela padronização e depois pelo modelo, tudo em um único fluxo.
- Ajuda a evitar erros e garante mais consistência.

| |precision|recall|f1-score|
|---|---|---|---|
|0|1.00|1.00|1.00|
|1|0.87|0.63|0.73|
|accuracy| | |1.00|
|macro avg|0.93|0.82|0.87|
|weighted avg|1.00|1.00|1.00|

- ``threshold = 0.5``: Define um limiar de decisão para classificar as transações como fraudulentas ou não. Se a probabilidade prevista pelo modelo for maior ou igual a 0.5, a transação será classificada como fraude (1); caso contrário, será classificada como não fraude (0).
- ``y_pred_threshold = (y_prob >= threshold).astype(int)``: Aplica o limiar de decisão às probabilidades previstas pelo modelo para gerar as previsões finais (y_pred_threshold). As transações com probabilidade maior ou igual a 0.3 serão classificadas como fraude (1), e as demais como não fraude (0).
- ``print(classification_report(y_test, y_pred_threshold))``: Imprime o relatório de classificação para avaliar o desempenho do modelo com o limiar de decisão aplicado, incluindo métricas como precisão, recall e F1-score para cada classe.

| |precision|recall|f1-score|
|---|---|---|---|
|0|1.00|1.00|1.00|
|1|0.87|0.66|0.75|
|accuracy| | |1.00|
|macro avg|0.94|0.83|0.88|
|weighted avg|1.00|1.00|1.00|
## Modelo XGBoost
- Ele é mais poderoso que o random forest para muitos problemas.
- O Boost é uma técnica onde vários modelos simples, geralmente arvores, são treinados em sequência, e cada novo modelo tenta corrigir os modelos anteriores
- Usando o `XGBClassifier()`:
- ``scale_pos_weight=10``: Ajusta o peso da classe positiva (fraude) para lidar com o desequilíbrio de classes, dando mais importância à classe minoritária durante o treinamento.
- ``use_label_encoder=False``: Desativa o uso do codificador de rótulos interno do XGBoost, permitindo que os rótulos sejam tratados como estão.
- ``eval_metric='logloss'``: Define a métrica de avaliação como log loss, que mede a performance do modelo em termos de probabilidade prevista para cada classe.

| |precision|recall|f1-score|
|---|---|---|---|
|0|1.00|1.00|1.00|
|1|0.94|0.85|0.89|
|accuracy| | |1.00|
|macro avg|0.97|0.93|0.95|
|weighted avg|1.00|1.00|1.00|

## Importância das variáveis
- `xgb.feature_importances_`: Obtém as importâncias das features do modelo XGBoost. Essas importâncias indicam a relevância de cada feature na tomada de decisão do modelo.
![alt text](./imgs/importFeatures.png)

## Hiperparâmetros
- `GridSearchCV`: Testa várias combinações para melhorar o modelo
## Explicabilidade SHAP
- Mostra como cada variável influencia a decisão do modelo (O impacto de cada variável no modelo).
![alt text](./imgs/shap.png)