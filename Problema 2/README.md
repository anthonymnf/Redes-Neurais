# Problema 2 — Rede MLP para detecção de ataques em redes de computadores

## 1. Objetivo

Este projeto implementa uma rede Perceptron Multicamadas (MLP) em **PyTorch** para classificar conexões de rede em duas classes:

- **0 — Normal:** conexão legítima.
- **1 — Ataque:** qualquer conexão identificada como um tipo de ataque.

Foi utilizado o conjunto de dados **NSL-KDD**, composto pelos arquivos `KDDTrain+.txt` e `KDDTest+.txt`. O desenvolvimento está registrado no notebook `MLP.ipynb`.

O objetivo é realizar o pré-processamento, implementar e comparar diferentes topologias de MLP, monitorar o treinamento, verificar o uso de parada antecipada (_Early Stopping_) e avaliar a arquitetura selecionada em um conjunto de teste separado.

## 2. Organização dos arquivos

A estrutura esperada para executar o notebook é:

```text
Problema 2/
├── archive/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── MLP.ipynb
└── README.md
```

Os arquivos do conjunto NSL-KDD devem estar na pasta `archive/`, conforme os caminhos relativos utilizados no notebook.

## 3. Dados utilizados e preparação

### 3.1. Carregamento e estrutura

Os arquivos foram carregados com `pandas.read_csv`, sem cabeçalho, utilizando os 43 nomes de colunas especificados no enunciado.

As dimensões verificadas foram:

| Arquivo         | Amostras | Colunas |
| --------------- | -------: | ------: |
| `KDDTrain+.txt` |  125.973 |      43 |
| `KDDTest+.txt`  |   22.544 |      43 |

Cada registro possui 41 atributos de entrada, o rótulo `attack_type` e a coluna `difficulty_level`. Esta última foi descartada, conforme solicitado.

Não foram encontrados valores ausentes nos dados carregados.

### 3.2. Binarização do alvo

O rótulo original foi convertido para classificação binária:

```python
y = (df_train["attack_type"] != "normal").astype("int64")
```

A mesma regra foi aplicada ao conjunto de teste. Assim, conexões normais receberam o rótulo 0 e todas as demais receberam o rótulo 1.

A distribuição original do conjunto de treinamento foi:

| Classe    |    Amostras |
| --------- | ----------: |
| Normal    |      67.343 |
| Ataque    |      58.630 |
| **Total** | **125.973** |

### 3.3. Divisão entre treinamento e validação

O conjunto `KDDTrain+` foi dividido em treinamento e validação, reservando 20% para validação. Foi utilizada divisão estratificada (`stratify=y`) e `random_state=42`, preservando aproximadamente a proporção das classes.

| Conjunto    | Amostras | Normal | Ataque |
| ----------- | -------: | -----: | -----: |
| Treinamento |  100.778 | 53,46% | 46,54% |
| Validação   |   25.195 | 53,46% | 46,54% |
| Teste       |   22.544 | 43,08% | 56,92% |

O conjunto `KDDTest+` foi mantido separado da divisão de treinamento/validação e reservado para a avaliação final. O `DataLoader` de validação foi configurado com `shuffle=False`.

### 3.4. Codificação dos atributos categóricos

Os atributos categóricos `protocol_type`, `service` e `flag` foram transformados com `OneHotEncoder(handle_unknown="ignore")`.

O encoder foi ajustado exclusivamente nos dados de treinamento e depois aplicado à validação e ao teste. As categorias aprendidas foram:

| Atributo                           | Categorias no treinamento |
| ---------------------------------- | ------------------------: |
| `protocol_type`                    |                         3 |
| `service`                          |                        69 |
| `flag`                             |                        11 |
| **Total de atributos codificados** |                    **83** |

O conjunto de teste contém ao menos uma categoria de serviço que não aparece no treinamento. O parâmetro `handle_unknown="ignore"` permite processar esses registros sem criar uma categoria a partir do teste. Essa escolha evita vazamento de informação do conjunto de teste para o pré-processamento.

### 3.5. Normalização dos atributos numéricos

Os 38 atributos numéricos foram normalizados com Z-score por meio de `StandardScaler`

O scaler foi ajustado somente com os dados de treinamento. As mesmas estatísticas foram aplicadas à validação e ao teste, evitando vazamento de dados.

Após a concatenação dos atributos numéricos normalizados com os atributos categóricos codificados, foram obtidas **121 entradas** para a MLP:

- 38 atributos numéricos;
- 83 atributos resultantes do One-Hot Encoding.

As verificações registradas no notebook indicaram ausência de valores `NaN` e infinitos. Os atributos numéricos do treinamento apresentaram média aproximadamente igual a 0 e desvio-padrão aproximadamente igual a 1. Os dados foram convertidos para `float32`, e os rótulos também foram organizados como `float32`, com dimensão `(n_amostras, 1)`.

## 4. Implementação da MLP em PyTorch

A rede foi implementada em uma classe que herda de `torch.nn.Module`. A construção das camadas ocultas é parametrizada pelo número de neurônios de cada camada e permite escolher entre ReLU, Tanh e Sigmoid. Nos experimentos registrados, foi utilizada a função **ReLU**.

A camada de saída possui um único neurônio e **não utiliza função de ativação**, pois a função `BCEWithLogitsLoss` combina internamente a operação de sigmoide com a perda de entropia cruzada binária.

A configuração de treinamento foi:

| Parâmetro                 | Configuração        |
| ------------------------- | ------------------- |
| Framework                 | PyTorch             |
| Função de perda           | `BCEWithLogitsLoss` |
| Otimizador                | Adam                |
| Learning rate             | 0,001               |
| Batch size                | 256                 |
| Máximo de épocas          | 50                  |
| Função de ativação oculta | ReLU                |
| Dispositivo utilizado     | CPU                 |

Os dados foram encapsulados em `TensorDataset` e carregados por `DataLoader`. O loader de treinamento utiliza embaralhamento (`shuffle=True`) e o de validação não utiliza (`shuffle=False`).

## 5. Treinamento, monitoramento e comparação de topologias

### 5.1. Arquitetura inicial

A primeira arquitetura avaliada foi:

```text
Entrada: 121 atributos
Camada oculta 1: 128 neurônios — ReLU
Camada oculta 2: 64 neurônios — ReLU
Saída: 1 neurônio — sem ativação
```

O treinamento foi executado por até 50 épocas. Em cada época foram calculadas as losses médias de treinamento e validação. O notebook também plota as duas curvas na mesma figura.

O melhor checkpoint foi armazenado de acordo com a menor loss de validação, e seus pesos foram restaurados antes da avaliação.

### 5.2. Comparação de arquiteturas

Foram comparadas quatro topologias, mantendo a entrada de 121 atributos, ReLU nas camadas ocultas, Adam com learning rate 0,001, batch size 256 e limite de 50 épocas.

| Arquitetura           | Parâmetros treináveis | Melhor época | Loss de validação |     Acurácia |     Precisão |       Recall |     F1-score |
| --------------------- | --------------------: | -----------: | ----------------: | -----------: | -----------: | -----------: | -----------: |
| MLP [64]              |                 7.873 |           44 |          0,010876 |     0,996666 |     0,995911 |     0,996930 |     0,996420 |
| MLP [128, 64]         |                23.937 |           45 |          0,010823 |     0,997142 |     0,997269 |     0,996589 |     0,996929 |
| MLP [256, 128]        |                64.257 |           40 |          0,010446 |     0,997103 |     0,997099 |     0,996674 |     0,996887 |
| **MLP [128, 64, 32]** |            **25.985** |       **24** |      **0,009926** | **0,997261** | **0,996761** | **0,997356** | **0,997059** |

A arquitetura **[128, 64, 32]** apresentou o maior F1-score e a menor loss de validação entre as quatro configurações. Por isso, foi selecionada para a avaliação final.

A diferença entre os F1-scores das arquiteturas é pequena. Portanto, os resultados indicam uma vantagem observada na divisão de validação utilizada, mas não demonstram, por si só, que a arquitetura escolhida será superior em qualquer outra amostra ou divisão dos dados.

### 5.3. Parada antecipada (Early Stopping)

O uso de Early Stopping foi investigado para reduzir treinamento desnecessário e limitar o sobreajuste. Nos experimentos específicos, foram utilizados:

- Máximo de 50 épocas;
- `PATIENCE = 15`;
- `MIN_DELTA = 0.0001`;
- Monitoramento da loss de validação;
- Restauração dos pesos associados à menor loss de validação observada.

Na arquitetura `[128, 64]`, o treinamento foi interrompido na época 47, e o melhor checkpoint foi o da época 32, com loss de validação 0,009803. As métricas de validação obtidas foram:

| Métrica  | Resultado com Early Stopping |
| -------- | ---------------------------: |
| Acurácia |                     0,997420 |
| Precisão |                     0,996678 |
| Recall   |                     0,997783 |
| F1-score |                     0,997230 |

A matriz de confusão, na ordem `[[TN, FP], [FN, TP]]`, foi:

```text
[[13430,    39],
 [   26, 11700]]
```

Na arquitetura selecionada `[128, 64, 32]`, o treinamento foi interrompido na época 39. A menor loss de validação ocorreu na época 24 e foi 0,009926. As métricas permaneceram iguais às obtidas na comparação original dessa arquitetura:

| Métrica  | Resultado com Early Stopping |
| -------- | ---------------------------: |
| Acurácia |                     0,997261 |
| Precisão |                     0,996761 |
| Recall   |                     0,997356 |
| F1-score |                     0,997059 |

Matriz de confusão:

```text
[[13431,    38],
 [   31, 11695]]
```

Portanto, para a arquitetura selecionada, o Early Stopping interrompeu o treinamento 11 épocas antes do limite de 50, sem alterar as métricas de validação nem o melhor checkpoint, que já havia sido encontrado na época 24.

## 6. Avaliação final no conjunto de teste

A arquitetura selecionada foi a MLP `[128, 64, 32]`. As probabilidades foram obtidas aplicando sigmoide aos logits produzidos pela rede. Em seguida, foi utilizado o limiar de decisão **0,5**, conforme solicitado.

Os resultados registrados para o conjunto `KDDTest+` foram:

| Métrica  |         Resultado |
| -------- | ----------------: |
| Acurácia | 0,786551 (78,66%) |
| Precisão | 0,925517 (92,55%) |
| Recall   | 0,679732 (67,97%) |
| F1-score | 0,783808 (78,38%) |

A matriz de confusão, com linhas representando a classe real e colunas a classe predita, foi:

| Classe real / predita | Normal (0) | Ataque (1) |
| --------------------- | ---------: | ---------: |
| Normal (0)            |      9.009 |        702 |
| Ataque (1)            |      4.110 |      8.723 |

Interpretação:

- **Verdadeiros negativos (TN): 9.009** — conexões normais corretamente classificadas como normais.
- **Falsos positivos (FP): 702** — conexões normais classificadas incorretamente como ataques.
- **Falsos negativos (FN): 4.110** — ataques classificados incorretamente como conexões normais.
- **Verdadeiros positivos (TP): 8.723** — ataques corretamente identificados.

O relatório de classificação registrado no notebook também apresentou:

| Classe | Precisão | Recall | F1-score | Suporte |
| ------ | -------: | -----: | -------: | ------: |
| Normal |     0,69 |   0,93 |     0,79 |   9.711 |
| Ataque |     0,93 |   0,68 |     0,78 |  12.833 |

As métricas de teste são consideravelmente inferiores às métricas de validação. Isso revela uma diferença importante entre o desempenho na divisão aleatória de `KDDTrain+` e a capacidade de generalização para `KDDTest+`. Por isso, o resultado de teste deve ser apresentado integralmente, sem se limitar às métricas elevadas de validação.

## 7. Diagnóstico complementar por tipo de ataque

Além da avaliação binária solicitada, foi feito um diagnóstico dos erros por `attack_type`, sem utilizar esse atributo como entrada do modelo.

O diagnóstico identificou 17 tipos de ataque presentes no teste que não aparecem no treinamento. Esses ataques inéditos totalizaram 3.750 registros, dos quais 2.064 não foram identificados pelo modelo.

Entre os ataques que já apareciam no treinamento, havia 9.083 registros no teste, dos quais 2.046 não foram identificados.

| Grupo de ataques                 | Tipos no teste | Registros no teste | Não identificados |
| -------------------------------- | -------------: | -----------------: | ----------------: |
| Ataques inéditos no treinamento  |             17 |              3.750 |             2.064 |
| Ataques presentes no treinamento |             20 |              9.083 |             2.046 |

Esse diagnóstico indica que a presença de ataques inéditos contribui para a dificuldade de generalização, mas não é a única causa: ataques já presentes no treinamento também foram classificados incorretamente. A frequência de cada tipo de ataque no treinamento e seu recall no teste ajudam a compreender essas diferenças. Resultados calculados com poucos exemplos devem ser interpretados com cautela.

## 8. Falsos positivos, falsos negativos e limiar de decisão

Em um Sistema de Detecção de Intrusão (IDS), o erro geralmente mais crítico é o **falso negativo**: uma conexão maliciosa é classificada como normal e o ataque pode passar despercebido. Esse erro pode permitir invasões, roubo de dados, interrupção de serviços ou comprometimento de sistemas.

O **falso positivo** ocorre quando uma conexão legítima é classificada como ataque. Embora também seja indesejável — pois pode gerar alertas desnecessários, consumir recursos e sobrecarregar a equipe de segurança —, em muitos cenários seu impacto é menor do que deixar um ataque real sem detecção.

Essa prioridade influencia o limiar de decisão:

- **Reduzir o limiar** tende a aumentar o recall, identificando mais ataques, mas também pode aumentar os falsos positivos e reduzir a precisão.
- **Aumentar o limiar** tende a reduzir os falsos positivos e aumentar a precisão, mas pode deixar mais ataques sem identificação, reduzindo o recall.

O notebook também avaliou limiares entre 0,10 e 0,70 no conjunto de validação. Alguns resultados ilustrativos foram:

| Limiar | Acurácia | Precisão | Recall | F1-score |
| -----: | -------: | -------: | -----: | -------: |
|   0,10 |   0,9937 |   0,9875 | 0,9991 |   0,9933 |
|   0,30 |   0,9972 |   0,9954 | 0,9986 |   0,9970 |
|   0,50 |   0,9973 |   0,9968 | 0,9974 |   0,9971 |
|   0,70 |   0,9971 |   0,9978 | 0,9960 |   0,9969 |

O limiar 0,5 foi mantido na avaliação final por ser o valor solicitado no enunciado. Em um IDS de produção, o limiar deveria ser escolhido considerando o custo operacional de cada tipo de erro, a criticidade dos ativos protegidos e a capacidade da equipe de analisar alertas. Se a prioridade for não deixar ataques passarem, pode ser justificável utilizar um limiar menor, desde que o volume adicional de falsos positivos seja administrável.

**Importante:** a análise de limiares foi feita com a validação, não com o conjunto de teste. Isso preserva o teste como avaliação final independente e evita ajustar a decisão aos resultados do conjunto reservado.

## 9. Conclusão

O projeto implementou uma MLP em PyTorch para detecção binária de conexões normais e ataques utilizando o NSL-KDD. O pré-processamento foi realizado de forma adequada: os atributos categóricos foram codificados, os numéricos foram normalizados com estatísticas exclusivamente do treinamento, `difficulty_level` foi descartado e os rótulos foram binarizados.

Foram comparadas quatro topologias. A arquitetura `[128, 64, 32]`, com 25.985 parâmetros treináveis, apresentou o melhor resultado na validação, com acurácia 0,997261, precisão 0,996761, recall 0,997356 e F1-score 0,997059. O experimento de Early Stopping nessa arquitetura interrompeu o treinamento na época 39 e preservou o melhor checkpoint da época 24.

Na avaliação do conjunto de teste, o modelo obteve acurácia de 78,66%, precisão de 92,55%, recall de 67,97% e F1-score de 78,38%. O recall mais baixo mostra que uma parcela relevante dos ataques não foi identificada. O diagnóstico por tipo de ataque evidencia dificuldades tanto com ataques inéditos quanto com alguns ataques já vistos durante o treinamento.

Assim, o projeto cumpre as etapas centrais solicitadas e demonstra que resultados muito elevados na validação não garantem, por si só, generalização para o conjunto de teste. Para uso real em segurança de redes, seria necessário investigar estratégias adicionais de generalização e avaliar cuidadosamente o compromisso entre falsos negativos e falsos positivos.

## 10. Reprodutibilidade e observações para entrega

- O notebook utilizado no desenvolvimento é `MLP.ipynb`.
- Os arquivos `KDDTrain+.txt` e `KDDTest+.txt` devem estar em `archive/`.
- A semente aleatória utilizada nos experimentos é `42`.
- O ambiente registrado no desenvolvimento utilizou PyTorch em CPU.
- O conjunto de teste não foi utilizado para ajustar o limiar nem para selecionar a arquitetura.
