# Problema 1 – Rede Adaline para Classificação de Retornos de Radares Ionosféricos

## 1. Introdução

A ionosfera é uma região da atmosfera terrestre situada aproximadamente entre 60 e 1.000 km de altitude, caracterizada pela presença de partículas ionizadas pela radiação solar. Seu monitoramento é relevante para telecomunicações, navegação por GPS e estudos de perturbações geomagnéticas. Radares de alta frequência (HF) podem sondar essa região por meio da emissão de pulsos de rádio e da análise dos sinais refletidos.

Este trabalho implementa uma rede **Adaline** (_Adaptive Linear Neuron_) para classificar retornos de radar em duas categorias: `good`, associada à presença de uma estrutura ionosférica coerente, e `bad`, que representa a ausência dessa estrutura. Foi utilizado o conjunto de dados **Ionosphere**, disponível no UCI Machine Learning Repository.

O objetivo é preparar os dados, comparar taxas de aprendizagem, avaliar o classificador e discutir os erros mais relevantes para o monitoramento automático.

## 2. Base de dados

O conjunto Ionosphere foi coletado pelo sistema de radar Goose Bay, no Labrador, Canadá. Possui 351 amostras, originalmente descritas por 34 atributos numéricos relacionados aos sinais obtidos pelo radar. As classes são `good` (225 amostras) e `bad` (126 amostras).

Para o problema, os rótulos foram codificados de forma bipolar:

- `good`: +1, indicando estrutura ionosférica coerente;
- `bad`: −1, indicando ausência de estrutura ionosférica coerente.

**Fonte:** [UCI Machine Learning Repository – Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere).

## 3. Preparação dos dados

### 3.1. Inspeção e limpeza

A base foi carregada utilizando a biblioteca `ucimlrepo`. Foram inspecionadas suas dimensões, os tipos de dados e a distribuição das classes. Também foram verificados valores ausentes, infinitos e atributos constantes.

Não foram encontrados valores ausentes nem infinitos. Entretanto, o atributo `Attribute2` apresentou variância igual a zero, sendo constante em todas as amostras. Esse atributo foi removido por não fornecer informação para a distinção entre as classes e por apresentar desvio padrão nulo, o que impossibilitaria sua padronização Z-score.

| Verificação                 |    Resultado |
| --------------------------- | -----------: |
| Amostras                    |          351 |
| Atributos originais         |           34 |
| Valores ausentes            |            0 |
| Valores infinitos           |            0 |
| Atributo constante removido | `Attribute2` |
| Atributos restantes         |           33 |

### 3.2. Divisão entre treinamento e teste

Os dados foram divididos em 80% para treinamento e 20% para teste, com estratificação (`stratify`) para preservar aproximadamente a proporção das classes nos dois subconjuntos. Foi utilizada a semente `random_state=42` para permitir a reprodução da divisão. Devido ao arredondamento do número de amostras, foram obtidos 280 exemplos de treinamento e 71 de teste.

| Subconjunto | `bad` (−1) | `good` (+1) |   Total |
| ----------- | ---------: | ----------: | ------: |
| Treinamento |        101 |         179 |     280 |
| Teste       |         25 |          46 |      71 |
| **Total**   |    **126** |     **225** | **351** |

### 3.3. Padronização Z-score

Os 33 atributos restantes foram padronizados pela transformação:

$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}
$$

em que $x_{ij}$ é o valor do atributo $j$ na amostra $i$, $\mu_j$ é a média do atributo e $\sigma_j$ é seu desvio padrão.

O normalizador foi ajustado somente com os dados de treinamento. Os parâmetros calculados nesse subconjunto foram então aplicados aos dados de teste. Dessa forma, evitou-se o vazamento de informações (_data leakage_), pois as estatísticas do conjunto de teste não participaram da preparação dos dados utilizados no ajuste do modelo.

A validação da transformação no treinamento apresentou média dos atributos igual a zero e desvio padrão igual a um, conforme esperado.

### 3.4. Justificativa algébrica da normalização para a regra Delta

O Adaline calcula uma saída linear:

$$
u_i=\mathbf{w}^{T}\mathbf{x}_i+b
$$

em que $\mathbf{w}$ é o vetor de pesos, $\mathbf{x}_i$ é o vetor de atributos e $b$ é o termo de polarização. O treinamento busca minimizar o erro quadrático:

$$
J(\mathbf{w},b)=\frac{1}{2N}\sum_{i=1}^{N}(y_i-u_i)^2
$$

A regra Delta atualiza os pesos de acordo com o gradiente da função de erro. Para uma amostra, a atualização pode ser representada por:

$$
\mathbf{w}\leftarrow\mathbf{w}+\eta(y_i-u_i)\mathbf{x}_i
$$

em que $\eta$ é a taxa de aprendizagem. A expressão mostra que a magnitude da atualização depende diretamente dos valores dos atributos. Quando eles possuem escalas muito diferentes, atributos de maior magnitude podem provocar atualizações maiores e dominar o ajuste dos pesos. Isso pode causar oscilações, dificultar a escolha da taxa de aprendizagem ou levar à divergência.

A curvatura da função quadrática está relacionada à matriz de produtos dos atributos, proporcional a $X^TX/N$. Diferenças expressivas entre as escalas dos atributos podem piorar o condicionamento dessa matriz e tornar a otimização mais sensível à taxa de aprendizagem. Para uma função quadrática com Hessiana $H$, uma condição usual de estabilidade do gradiente em lote é:

$$
0<\eta<\frac{2}{\lambda_{\max}(H)}
$$

A padronização Z-score coloca os atributos em escalas comparáveis, reduzindo diferenças excessivas de magnitude e favorecendo um processo de otimização mais estável. Ela não garante convergência para qualquer taxa de aprendizagem, mas melhora as condições numéricas do treinamento e facilita a seleção de $\eta$.

## 4. Implementação e treinamento do Adaline

### 4.1. Configuração

A implementação foi realizada em Python com o `SGDClassifier`, da biblioteca Scikit-learn, utilizando a função de perda quadrática (`loss="squared_error"`), adequada ao treinamento do Adaline. A regularização foi desativada (`penalty=None`) para aproximar o treinamento do Adaline clássico. A taxa foi configurada como constante (`learning_rate="constant"`).

O método `partial_fit` foi chamado sucessivamente para controlar as épocas e registrar o erro após cada uma delas.

| Parâmetro               | Configuração                |
| ----------------------- | --------------------------- |
| Implementação           | `SGDClassifier`             |
| Função de perda         | `squared_error`             |
| Regularização           | Desativada (`penalty=None`) |
| Aprendizagem            | Constante                   |
| Número máximo de épocas | 200                         |
| Intercepto              | Ativado                     |
| Embaralhamento          | Ativado                     |
| Semente aleatória       | 42                          |
| Parada antecipada       | Desativada (`tol=None`)     |

### 4.2. Experimentos com diferentes taxas

Foram testadas as taxas:

$$
\eta\in\{10^{-4},10^{-3},10^{-2},5\times10^{-2},10^{-1}\}
$$

Todos os experimentos utilizaram o mesmo conjunto de treinamento e 200 épocas. Ao final de cada época, a saída linear do modelo foi obtida por `decision_function`, e calculou-se o erro médio quadrático:

$$
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-u_i)^2
$$

A saída linear foi utilizada porque o Adaline ajusta seus pesos com base na diferença entre o valor desejado e a saída contínua da rede, antes da decisão de classe.

| Taxa de aprendizagem ($\eta$) | MSE na primeira época |           MSE final | Menor MSE observado |
| ----------------------------: | --------------------: | ------------------: | ------------------: |
|                        0,0001 |            0,92380136 |          0,38129442 |          0,38129442 |
|                         0,001 |            0,59546766 |      **0,37037080** |      **0,37037080** |
|                          0,01 |            0,44367302 |          0,44683676 |          0,43912938 |
|                          0,05 |      244.541,94487689 | $5,52\times10^{23}$ |    244.541,94487689 |
|                           0,1 |   $4,14\times10^{24}$ | $5,97\times10^{24}$ | $1,54\times10^{24}$ |

As curvas de convergência foram construídas para as cinco taxas. Foi utilizada escala logarítmica no eixo do erro para permitir a visualização conjunta dos resultados, inclusive dos experimentos divergentes. Também foi elaborado um gráfico em escala linear para comparar com mais detalhe as taxas 0,0001, 0,001 e 0,01.

### 4.3. Análise e escolha da taxa de aprendizagem

As taxas 0,05 e 0,1 provocaram divergência, pois o erro quadrático atingiu valores extremamente elevados. Isso indica que os passos de atualização foram excessivos para a configuração utilizada.

A taxa 0,01 apresentou redução inicial, mas não manteve uma queda contínua: seu MSE mínimo foi 0,43912938 e o valor final aumentou para 0,44683676. A taxa 0,0001 apresentou redução suave, porém mais lenta, terminando com MSE de 0,38129442.

A taxa **0,001** apresentou o comportamento mais adequado entre as alternativas testadas: sua curva diminuiu de forma estável e alcançou o menor MSE final, 0,37037080. Portanto, foi selecionada para a avaliação no conjunto de teste. Essa escolha é válida para a configuração e os dados deste experimento, não sendo uma taxa universalmente ótima para qualquer implementação do Adaline.

## 5. Avaliação do modelo no conjunto de teste

O modelo treinado com $\eta=0{,}001$ foi utilizado para classificar as 71 amostras do conjunto de teste, que não participaram do ajuste dos pesos.

### 5.1. Matriz de confusão

A matriz foi organizada com as classes na ordem $[-1,+1]$, tanto nas linhas (classes reais) quanto nas colunas (classes previstas):

| Classe real | Previsto: bad (−1) | Previsto: good (+1) |
| ----------- | -----------------: | ------------------: |
| bad (−1)    |                 19 |                   6 |
| good (+1)   |                  0 |                  46 |

Assim, 19 amostras `bad` foram classificadas corretamente, enquanto 6 amostras `bad` foram previstas como `good`. Todas as 46 amostras `good` foram classificadas corretamente.

### 5.2. Métricas

Para precisão, recall e F1-score, foi considerada a classe `bad` (−1) como positiva. Nessa convenção, VP = 19, FN = 6 e FP = 0.

A acurácia global é a proporção de classificações corretas:

$$
Acurácia=\frac{VP+VN}{N}=\frac{19+46}{71}\approx0{,}9155
$$

A precisão para `bad` é:

$$
Precisão=\frac{VP}{VP+FP}=\frac{19}{19+0}=1{,}0000
$$

O recall para `bad` é:

$$
Recall=\frac{VP}{VP+FN}=\frac{19}{19+6}=0{,}7600
$$

O F1-score é a média harmônica entre precisão e recall:

$$
F1=2\cdot\frac{Precisão\cdot Recall}{Precisão+Recall}\approx0{,}8636
$$

| Métrica             |        Resultado |
| ------------------- | ---------------: |
| Acurácia global     |  0,9155 (91,55%) |
| Precisão para `bad` | 1,0000 (100,00%) |
| Recall para `bad`   |  0,7600 (76,00%) |
| F1-score para `bad` |  0,8636 (86,36%) |

A acurácia de 91,55% indica que o classificador acertou 65 das 71 amostras. A precisão de 100% significa que todas as amostras previstas como `bad` realmente pertenciam a essa classe. Entretanto, o recall de 76% mostra que o modelo identificou 19 das 25 amostras `bad`, deixando seis sem identificação. Por isso, a acurácia deve ser interpretada junto às métricas por classe, pois os diferentes erros podem ter consequências distintas na aplicação.

## 6. Erro mais crítico em uma aplicação real

Considerando `bad` (−1) como a classe positiva, o erro mais crítico no cenário proposto é o **falso negativo**: uma amostra realmente `bad` classificada como `good`.

Esse erro é preocupante porque o sistema poderia indicar a presença de uma estrutura ionosférica coerente quando o retorno não apresenta essa característica. Em uma aplicação operacional, isso poderia deixar de sinalizar uma condição que merece investigação, como ausência de estrutura, possível falha de transmissão ou interferência, comprometendo a confiabilidade do monitoramento.

Neste experimento, ocorreram seis falsos negativos entre as 25 amostras reais `bad`, correspondendo a 24% dessa classe. Embora a precisão tenha sido de 100%, o recall de 76% demonstra que nem todos os retornos ruins foram detectados.

O erro oposto, o falso positivo — classificar um retorno `good` como `bad` — também é indesejável, pois pode gerar alarmes ou verificações desnecessárias. Entretanto, no contexto descrito, deixar de identificar um retorno potencialmente problemático pode ser mais prejudicial do que solicitar uma verificação adicional.

Assim, em um sistema real, seria importante priorizar a redução dos falsos negativos e elevar o recall da classe `bad`, considerando também os custos dos falsos positivos. A investigação de outros limiares de decisão ou estratégias de treinamento poderia ser realizada em uma etapa futura, com dados de validação próprios, sem ajustar o modelo com base no conjunto de teste.

## 7. Conclusão

Foi implementada e avaliada uma rede Adaline para classificar retornos do conjunto Ionosphere. A preparação dos dados identificou um atributo constante, removido antes do treinamento, e não encontrou valores ausentes ou infinitos. Os 33 atributos restantes foram padronizados por Z-score, com os parâmetros de normalização ajustados exclusivamente no conjunto de treinamento.

Foram comparadas cinco taxas de aprendizagem, mantendo 200 épocas e a mesma divisão dos dados. As taxas 0,05 e 0,1 apresentaram divergência, enquanto 0,01 não manteve redução contínua do erro. A taxa 0,001 apresentou a convergência mais adequada entre as alternativas avaliadas e o menor MSE final, sendo selecionada para o teste.

No conjunto de teste, o modelo obteve acurácia de 91,55%, precisão de 100%, recall de 76% e F1-score de 86,36% para a classe `bad`. Apesar do resultado global satisfatório, a matriz de confusão mostrou seis falsos negativos. O resultado reforça a importância de analisar as métricas por classe e considerar os custos dos erros em aplicações reais. Para o monitoramento ionosférico descrito, a identificação de retornos `bad` incorretamente classificados como `good` merece atenção especial.
