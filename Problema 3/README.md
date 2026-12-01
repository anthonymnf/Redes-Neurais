# Problema 3 — Rede CNN para Classificação de Uso e Cobertura do Solo em Imagens de Satélite (EuroSAT RGB)

Relatório do projeto de classificação de imagens de satélite do dataset **EuroSAT (versão RGB)** com uma Rede Neural Convolucional implementada em **PyTorch**. O trabalho compara duas versões da mesma topologia: uma treinada **sem** e outra **com data augmentation**.

> **Código:** [`CNN.ipynb`](CNN.ipynb) — todas as tabelas e figuras deste relatório são saídas desse notebook (as figuras estão em [`images/`](images/)).

---

## Sumário

1. [Resumo dos resultados](#resumo-dos-resultados)
2. [Ambiente e reprodutibilidade](#ambiente-e-reprodutibilidade)
3. [Tarefa 1 — Preparação dos dados](#tarefa-1--preparação-dos-dados)
4. [Tarefa 2 — Topologia da CNN](#tarefa-2--topologia-da-cnn)
5. [Tarefa 3 — Treinamento e monitoramento](#tarefa-3--treinamento-e-monitoramento)
6. [Tarefa 4 — Avaliação no conjunto de teste](#tarefa-4--avaliação-no-conjunto-de-teste)
7. [Tarefa 5 — Data augmentation](#tarefa-5--data-augmentation)
8. [Limitações e observações](#limitações-e-observações)
9. [Estrutura do repositório e como executar](#estrutura-do-repositório-e-como-executar)
10. [Referências](#referências)

---

## Resumo dos resultados

| Métrica (conjunto de teste, 4.050 imagens) | CNN sem data augmentation | CNN com data augmentation |
|:--|--:|--:|
| Época selecionada (menor loss de validação) | 7 | 29 |
| Menor loss de validação | 0,3144 | 0,1565 |
| **Acurácia global** | **90,20%** | **94,89%** |
| Precisão macro | 0,8992 | 0,9475 |
| Recall macro | 0,9007 | 0,9482 |
| **F1-score macro** | **0,8986** | **0,9477** |
| Imagens classificadas incorretamente | 397 | 207 |
| Tempo de treino (30 épocas, CPU) | 115,8 min | 119,4 min |

O data augmentation reduziu em ~48% os erros no teste (397 → 207), elevou a acurácia em +4,69 p.p. e o F1 macro em +4,91 p.p., e praticamente eliminou o sobreajuste observado no modelo base.

---

## Ambiente e reprodutibilidade

| Item | Valor |
|:--|:--|
| Framework | PyTorch 2.14.1 (CPU) + torchvision |
| Dispositivo | CPU (sem GPU) |
| Semente aleatória | `SEED = 42` (`random`, `numpy`, `torch`, `train_test_split` e `torch.Generator` dos DataLoaders) |
| Dataset | `torchvision.datasets.EuroSAT` (versão RGB, `download=True`) |
| Bibliotecas auxiliares | scikit-learn (divisão e métricas), matplotlib, seaborn, pandas, numpy |

---

## Tarefa 1 — Preparação dos dados

### 1.1 Carregamento e verificação

O EuroSAT RGB foi carregado com `datasets.EuroSAT`. O dataset possui **27.000 imagens** RGB de **64 × 64 pixels** (10 m/pixel, satélite Sentinel-2) em **10 classes**.

![Exemplo de amostra](images/01_exemplo_amostra.png)

### 1.2 Quantidade de imagens por classe

| Índice | Classe | Nº de imagens | Percentual |
|:--:|:--|--:|--:|
| 0 | AnnualCrop (cultura anual) | 3.000 | 11,11% |
| 1 | Forest (floresta) | 3.000 | 11,11% |
| 2 | HerbaceousVegetation (vegetação herbácea) | 3.000 | 11,11% |
| 3 | Highway (rodovia) | 2.500 | 9,26% |
| 4 | Industrial (área industrial) | 2.500 | 9,26% |
| 5 | Pasture (pastagem) | 2.000 | 7,41% |
| 6 | PermanentCrop (cultura permanente) | 2.500 | 9,26% |
| 7 | Residential (área residencial) | 3.000 | 11,11% |
| 8 | River (rio) | 2.500 | 9,26% |
| 9 | SeaLake (mar ou lago) | 3.000 | 11,11% |
| | **Total** | **27.000** | **100%** |

![Distribuição de imagens por classe](images/02_distribuicao_classes.png)

**O conjunto é balanceado?** Ele é **aproximadamente balanceado, mas não perfeitamente**. As classes têm entre 2.000 e 3.000 imagens: a razão entre a maior e a menor classe é de 3.000 / 2.000 = **1,5 : 1**, e nenhuma classe foge muito da proporção ideal de 10% (varia de 7,41% a 11,11%). Esse desbalanceamento é leve e não exige técnicas de correção (como *oversampling* ou pesos de classe), mas tem duas consequências práticas que foram consideradas no projeto:

- A **acurácia global** favorece ligeiramente as classes maiores; por isso, além dela, são reportados **precisão, recall e F1 por classe** e as **médias macro** (que dão o mesmo peso a todas as classes).
- A divisão dos dados foi **estratificada**, para que a proporção de cada classe seja a mesma em treino, validação e teste.

### 1.3 Grade com cinco imagens por classe

Foram sorteadas 5 imagens aleatórias de cada classe (com semente fixa).

![Cinco imagens de cada classe](images/03_grade_5_por_classe.png)

Já na inspeção visual é possível antecipar a dificuldade do problema: classes como `AnnualCrop`, `PermanentCrop`, `Pasture` e `HerbaceousVegetation` compartilham tons de verde/marrom e texturas parecidas, enquanto `Forest`, `SeaLake` e `Residential` possuem padrões bem característicos.

### 1.4 Divisão estratificada 70% / 15% / 15%

A divisão foi feita em duas etapas com `train_test_split(..., stratify=targets, random_state=42)`: primeiro 85% / 15% (teste) e depois o conjunto de 85% foi dividido com `test_size = 0,15 / 0,85`, resultando em 70% / 15% / 15% do total.

| Classe | Treino | Validação | Teste | Total |
|:--|--:|--:|--:|--:|
| AnnualCrop | 2.100 | 450 | 450 | 3.000 |
| Forest | 2.100 | 450 | 450 | 3.000 |
| HerbaceousVegetation | 2.099 | 451 | 450 | 3.000 |
| Highway | 1.750 | 375 | 375 | 2.500 |
| Industrial | 1.750 | 375 | 375 | 2.500 |
| Pasture | 1.400 | 300 | 300 | 2.000 |
| PermanentCrop | 1.750 | 375 | 375 | 2.500 |
| Residential | 2.100 | 450 | 450 | 3.000 |
| River | 1.750 | 375 | 375 | 2.500 |
| SeaLake | 2.100 | 450 | 450 | 3.000 |
| **Total** | **18.899 (70,00%)** | **4.051 (15,00%)** | **4.050 (15,00%)** | **27.000** |

A estratificação foi preservada em todas as classes (a diferença máxima é de 1 imagem, por arredondamento).

### 1.5 Conversão para tensor e normalização Z-score

1. As imagens foram convertidas com `transforms.ToTensor()`, que produz tensores `float32` no intervalo **[0, 1]**.
2. A média e o desvio-padrão por canal foram calculados **apenas sobre as 18.899 imagens de treino** (77.410.304 pixels por canal), usando variância populacional `E[X²] − E[X]²` acumulada em `float64`:

| Canal | Média | Desvio-padrão |
|:--:|--:|--:|
| R | 0,344829 | 0,203084 |
| G | 0,380553 | 0,137132 |
| B | 0,408277 | 0,115618 |

3. A normalização `transforms.Normalize(mean, std)` com esses valores foi aplicada a treino, validação e teste (evitando vazamento de informação dos conjuntos de validação e teste para o pré-processamento).

Um batch de treino resultou em tensor `[64, 3, 64, 64]` (`float32`) com valores entre −1,70 e 5,12 — esperado após o Z-score, já que o valor deixou de estar restrito a [0, 1].

### 1.6 DataLoaders

| Conjunto | Batch size | Embaralhamento | Nº de batches |
|:--|:--:|:--:|:--:|
| Treino | 64 | **Sim** (`torch.Generator` com semente 42) | 296 |
| Validação | 64 | Não | 64 |
| Teste | 64 | Não | 64 |

---

## Tarefa 2 — Topologia da CNN

A classe `CNN_EuroSAT` implementa exatamente a topologia solicitada:

```
Entrada            3 × 64 × 64
 │
 ├─ Conv2d(3 → 32,  3×3, stride 1, padding 1) + ReLU  →  32 × 64 × 64
 ├─ MaxPool2d(2×2, stride 2)                          →  32 × 32 × 32
 │
 ├─ Conv2d(32 → 64, 3×3, stride 1, padding 1) + ReLU  →  64 × 32 × 32
 ├─ MaxPool2d(2×2, stride 2)                          →  64 × 16 × 16
 │
 ├─ Conv2d(64 → 128, 3×3, stride 1, padding 1) + ReLU → 128 × 16 × 16
 ├─ MaxPool2d(2×2, stride 2)                          → 128 × 8 × 8
 │
 ├─ Flatten                                           →  8192
 ├─ Linear(8192 → 128) + ReLU                         →  128
 └─ Linear(128 → 10)   (sem softmax — logits)         →  10
```

### Parâmetros por camada

| Camada | Cálculo | Parâmetros |
|:--|:--|--:|
| `conv1` | 3·32·3·3 + 32 | 896 |
| `conv2` | 32·64·3·3 + 64 | 18.496 |
| `conv3` | 64·128·3·3 + 128 | 73.856 |
| `fc1` | 8192·128 + 128 | 1.048.704 |
| `fc2` | 128·10 + 10 | 1.290 |
| **Total** | | **1.143.242** |

Cerca de 92% dos parâmetros estão na primeira camada totalmente conectada, o que torna essa camada a principal candidata a memorizar o conjunto de treino (veja a análise de overfitting).

### Configuração de treinamento

| Hiperparâmetro | Valor |
|:--|:--|
| Função de perda | `nn.CrossEntropyLoss()` (aplica `log_softmax` internamente — **não há softmax na saída**) |
| Otimizador | Adam, `lr = 0,001` |
| Batch size | 64 |
| Épocas | 30 |
| Critério de seleção | pesos da época com menor loss de validação (`copy.deepcopy(state_dict)`) |

---

## Tarefa 3 — Treinamento e monitoramento

A CNN foi treinada por **30 épocas**, registrando loss e acurácia de treino e validação a cada época. Ao final, os pesos da época com **menor loss de validação** foram restaurados.

### Histórico de treinamento (modelo sem data augmentation)

| Época | Loss treino | Acc. treino | Loss val. | Acc. val. | |
|:--:|--:|--:|--:|--:|:--|
| 1 | 0,9643 | 64,74% | 0,7557 | 71,91% | ✔ melhor até então |
| 2 | 0,5635 | 79,76% | 0,4903 | 82,62% | ✔ |
| 3 | 0,4385 | 84,71% | 0,4468 | 84,67% | ✔ |
| 4 | 0,3338 | 88,29% | 0,5375 | 81,86% | |
| 5 | 0,2748 | 90,44% | 0,3803 | 86,87% | ✔ |
| 6 | 0,2167 | 92,30% | 0,3169 | 90,00% | ✔ |
| **7** | **0,1735** | **93,83%** | **0,3144** | **89,66%** | **✔ MELHOR (pesos selecionados)** |
| 8 | 0,1490 | 94,77% | 0,3229 | 90,25% | |
| 9 | 0,1172 | 95,85% | 0,4279 | 87,63% | |
| 10 | 0,0949 | 96,73% | 0,4397 | 88,55% | |
| 11 | 0,0700 | 97,63% | 0,4596 | 87,53% | |
| 12 | 0,0682 | 97,65% | 0,4131 | 90,25% | |
| 13 | 0,0435 | 98,50% | 0,4297 | 90,05% | |
| 14 | 0,0746 | 97,36% | 0,3973 | 90,10% | |
| 15 | 0,0385 | 98,74% | 0,4501 | 89,93% | |
| 16 | 0,0489 | 98,33% | 0,4865 | 88,25% | |
| 17 | 0,0542 | 98,33% | 0,4945 | 88,62% | |
| 18 | 0,0422 | 98,64% | 0,4458 | 89,46% | |
| 19 | 0,0386 | 98,81% | 0,4650 | 90,59% | |
| 20 | 0,0369 | 98,76% | 0,4475 | 90,47% | |
| 21 | 0,0353 | 98,81% | 0,5432 | 88,79% | |
| 22 | 0,0459 | 98,49% | 0,4785 | 89,61% | |
| 23 | 0,0171 | 99,43% | 0,4788 | 89,98% | |
| 24 | 0,0518 | 98,30% | 0,5465 | 89,66% | |
| 25 | 0,0256 | 99,07% | 0,5330 | 89,71% | |
| 26 | 0,0265 | 99,06% | 0,5449 | 89,56% | |
| 27 | 0,0277 | 99,09% | 0,6874 | 86,65% | |
| 28 | 0,0362 | 98,79% | 0,5503 | 89,85% | |
| 29 | 0,0249 | 99,23% | 0,5510 | 89,51% | |
| 30 | 0,0063 | 99,83% | 0,5338 | 90,87% | |

**Época selecionada: 7** (loss de validação = 0,3144). Tempo total: 115,82 min em CPU (~230 s/época).

### Curvas de loss e acurácia

![Curva de loss — sem data augmentation](images/04_baseline_curva_loss.png)

![Curva de acurácia — sem data augmentation](images/05_baseline_curva_acuracia.png)

### Análise de sobreajuste (overfitting)

**Há evidências claras de overfitting**, em três pontos:

1. **Até a época 7**, treino e validação melhoram juntos: a loss de validação cai de 0,7557 para 0,3144 e a acurácia de validação sobe de 71,9% para ~90%. A rede está aprendendo características que generalizam.
2. **Depois da época 7**, a loss de treino continua despencando (0,1735 → **0,0063**), enquanto a loss de validação **sobe** e oscila (0,3144 → 0,4–0,69, com um pico de 0,6874 na época 27). O modelo passa a se ajustar a particularidades do conjunto de treino.
3. **A distância entre as curvas só aumenta.** O gap de acurácia (treino − validação) vai de 4,2 p.p. na época 7 para **8,96 p.p. na época 30** (99,83% vs 90,87%), e o gap de loss (validação − treino) vai de 0,14 para **0,53**. A média do gap de acurácia nas últimas 10 épocas é de 9,6 p.p.

**Nuance importante:** a acurácia de validação *não piora* após a época 7 — ela se mantém estagnada entre ~87% e ~91% (chegando a 90,87% na época 30). O que se deteriora é a **loss**, o que indica que a rede continua acertando aproximadamente o mesmo número de imagens, porém com **confiança excessiva nos erros** (probabilidades extremas para a classe errada). Como o critério pedido é a menor loss de validação, a época 7 é a selecionada. Esse comportamento é típico de uma rede com muitos parâmetros (1,14 M, dos quais 92% na camada `fc1`) treinada em apenas ~19 mil imagens, sem nenhuma regularização.

### Necessidade de parada antecipada

A parada antecipada **é necessária**: a partir da época 7 não há ganho de generalização, e as 23 épocas seguintes consomem tempo (≈ 90 min em CPU) sem melhorar o modelo. Neste projeto, as 30 épocas foram executadas por completo (como pedido no enunciado) e os **pesos da época 7 foram guardados e restaurados**. Simulando a parada antecipada com *paciência = 5* (qualquer redução da loss de validação conta como melhora):

| Item | Valor |
|:--|:--|
| Melhor época | 7 (val. loss = 0,3144) |
| Épocas sem melhora | 8, 9, 10, 11, 12 |
| Interrupção hipotética | final da **época 12** |
| Pesos preservados | época 7 |
| Épocas economizadas | 18 |

---

## Tarefa 4 — Avaliação no conjunto de teste

Avaliação com os pesos da **época 7** nas **4.050 imagens de teste**.

### Resultados globais

| Métrica | Valor |
|:--|--:|
| **Acurácia global** | **90,20%** (3.653 acertos / 397 erros) |
| Precisão macro | 0,8992 |
| Recall macro | 0,9007 |
| **F1-score macro** | **0,8986** |

### Matriz de confusão (10 × 10)

![Matriz de confusão — sem data augmentation](images/06_baseline_matriz_confusao.png)

Versão numérica (linhas = classe real; colunas = classe prevista):

| Real \ Prevista | Annual | Forest | Herb. | Highway | Indust. | Pasture | Perm. | Resid. | River | SeaLake |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **AnnualCrop** | **415** | 1 | 3 | 0 | 0 | 13 | 5 | 0 | 9 | 4 |
| **Forest** | 0 | **444** | 2 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| **HerbaceousVegetation** | 10 | 5 | **354** | 3 | 8 | 7 | 57 | 2 | 3 | 1 |
| **Highway** | 4 | 0 | 5 | **305** | 10 | 5 | 22 | 2 | 22 | 0 |
| **Industrial** | 0 | 0 | 1 | 10 | **356** | 0 | 2 | 6 | 0 | 0 |
| **Pasture** | 2 | 8 | 4 | 1 | 0 | **279** | 2 | 0 | 2 | 2 |
| **PermanentCrop** | 27 | 0 | 9 | 7 | 1 | 8 | **316** | 1 | 6 | 0 |
| **Residential** | 0 | 0 | 3 | 1 | 25 | 0 | 2 | **419** | 0 | 0 |
| **River** | 11 | 6 | 2 | 14 | 0 | 13 | 3 | 0 | **326** | 0 |
| **SeaLake** | 0 | 7 | 0 | 0 | 0 | 2 | 0 | 0 | 2 | **439** |

### Métricas por classe

| Classe | Precisão | Recall | F1-score | Suporte |
|:--|--:|--:|--:|--:|
| AnnualCrop | 0,8849 | 0,9222 | 0,9032 | 450 |
| Forest | 0,9427 | 0,9867 | 0,9642 | 450 |
| HerbaceousVegetation | 0,9243 | 0,7867 | 0,8499 | 450 |
| Highway | 0,8944 | 0,8133 | 0,8520 | 375 |
| Industrial | 0,8900 | 0,9493 | 0,9187 | 375 |
| Pasture | 0,8429 | 0,9300 | 0,8843 | 300 |
| PermanentCrop | 0,7726 | 0,8427 | 0,8061 | 375 |
| Residential | 0,9744 | 0,9311 | 0,9523 | 450 |
| River | 0,8811 | 0,8693 | 0,8752 | 375 |
| SeaLake | 0,9843 | 0,9756 | 0,9799 | 450 |
| **Média macro** | **0,8992** | **0,9007** | **0,8986** | 4.050 |
| Média ponderada | 0,9042 | 0,9020 | 0,9017 | 4.050 |

**Melhores classes:** `SeaLake` (F1 0,980), `Forest` (0,964) e `Residential` (0,952) — classes com assinaturas visuais homogêneas (água aberta, copa contínua, malha urbana densa). **Piores classes:** `PermanentCrop` (0,806), `HerbaceousVegetation` (0,850; recall de apenas 78,7%) e `Highway` (0,852; recall de 81,3%).

### Os três pares de classes mais confundidos

O critério foi a soma dos erros nos dois sentidos (`cm[i,j] + cm[j,i]`):

| # | Par | A → B | B → A | Total de confusões |
|:--:|:--|--:|--:|--:|
| 1 | HerbaceousVegetation ↔ PermanentCrop | 57 | 9 | **66** |
| 2 | Highway ↔ River | 22 | 14 | **36** |
| 3 | AnnualCrop ↔ PermanentCrop | 5 | 27 | **32** |

*(Logo abaixo do top 3 aparecem Residential ↔ Industrial, com 31 confusões — 25 imagens residenciais previstas como industriais — e Highway ↔ PermanentCrop, com 29.)*

### Exemplos de imagens classificadas incorretamente

A figura mostra os primeiros 12 erros do conjunto de teste pertencentes aos três pares (a seleção segue a ordem do conjunto, não é uma escolha manual dos casos mais ilustrativos):

![Erros do modelo sem data augmentation](images/07_baseline_erros.png)

### Por que a rede confunde esses pares?

> As explicações abaixo são interpretações a partir das imagens e das características do Sentinel-2 RGB a 10 m/pixel; não foram verificadas com experimentos adicionais (como mapas de ativação ou análise espectral).

**1. HerbaceousVegetation ↔ PermanentCrop (66 erros; de longe a maior confusão).** São classes de **vegetação de baixa estatura sem geometria marcante**. Nas imagens erradas, ambas têm paleta semelhante (verde-oliva, marrom e bege) e textura irregular e granulada. O modelo cometeu **57 erros num único sentido** (herbácea → cultura permanente), o que sugere um viés: a classe `PermanentCrop` funciona como "destino padrão" para texturas vegetais heterogêneas, e ela é de fato a de menor precisão (0,77). Culturas permanentes (pomares, vinhedos, oliveiras) a 10 m de resolução deixam de ser árvores individualizadas e viram uma textura de linhas espaçadas sobre solo exposto — muito parecida com a de vegetação herbácea esparsa sobre solo seco. Os exemplos mostram imagens de herbácea com manchas de solo nu e relevo ondulado, que reforçam essa ambiguidade.

**2. Highway ↔ River (36 erros).** Ambas são **estruturas lineares e estreitas que atravessam a cena**, e a distinção depende de detalhes sutis. Nos exemplos, vê-se que: (i) as rodovias aparecem frequentemente **ao lado de canais e rios**, e as imagens de `Highway` contêm faixas escuras e esverdeadas (canais, taludes e faixas de vegetação ao longo da via); (ii) o asfalto, a 10 m, tem apenas 1–3 pixels de largura e fica com cor cinza-azulada/escura, **espectralmente próxima da água** em RGB; (iii) a imagem de `River` do exemplo traz uma **estrada e uma ponte** ao lado do rio, ou seja, o rótulo "River" e o rótulo "Highway" competem pelo mesmo conteúdo. Parte desses casos é, na prática, **ambiguidade de rótulo** (a imagem contém os dois objetos).

**3. AnnualCrop ↔ PermanentCrop (32 erros; 27 deles de PermanentCrop → AnnualCrop).** São classes de **uso agrícola**, com talhões retangulares e padrões de linhas. A diferença entre cultura anual (ciclos de plantio/colheita, solo exposto em parte do ano) e permanente (pomares, vinhedos) é **fenológica/temporal** e em uma única imagem RGB ela se reduz a pequenas diferenças de textura e cor. Uma imagem de `PermanentCrop` com talhões grandes e de cor uniforme é visualmente indistinguível de uma de `AnnualCrop`.

**Observação geral:** os três pares envolvem classes **semanticamente e visualmente próximas**, em que a informação decisiva muitas vezes é espectral (o infravermelho próximo e o *red edge*, que distinguem vegetação, água e solo, **não estão** disponíveis na versão RGB) ou temporal. Ao mesmo tempo, o fato de a rede sem regularização ter memorizado o treino (99,8% de acurácia) mas errar justamente nessas fronteiras ambíguas é consistente com o overfitting identificado na Tarefa 3.

---

## Tarefa 5 — Data augmentation

### 5.1 Transformações aplicadas

Foi treinada uma **nova CNN com a mesma topologia (1.143.242 parâmetros) e os mesmos hiperparâmetros** (Adam, lr = 0,001, batch 64, 30 épocas, seleção pela menor loss de validação), com as sementes reinicializadas. A única mudança foi o pipeline de transformação do **conjunto de treino**:

| Ordem | Transformação | Parâmetros |
|:--:|:--|:--|
| 1 | `RandomHorizontalFlip` | p = 0,5 |
| 2 | `RandomVerticalFlip` | p = 0,5 |
| 3 | `RandomRotation` | ângulo uniforme em [−90°, +90°], interpolação bilinear, `fill = (88, 97, 104)` (≈ média RGB do treino) |
| 4 | `ToTensor` | → [0, 1] |
| 5 | `Normalize` | **mesma** média e desvio-padrão do experimento anterior |

Validação e teste continuam usando apenas `ToTensor + Normalize`. As transformações são sorteadas novamente a cada acesso à imagem (a cada época).

![Exemplo de data augmentation: imagem original e três versões transformadas](images/08_augmentation_exemplos.png)

Na figura, os cantos cinza são a região preenchida com a cor média após a rotação (a imagem rotacionada não cobre todo o quadrado de 64×64).

### 5.2 Histórico de treinamento (com data augmentation)

| Época | Loss treino | Acc. treino | Loss val. | Acc. val. | |
|:--:|--:|--:|--:|--:|:--|
| 1 | 1,0268 | 61,84% | 1,0128 | 65,27% | ✔ |
| 2 | 0,6620 | 76,26% | 0,7309 | 74,23% | ✔ |
| 3 | 0,5568 | 80,06% | 0,8220 | 71,88% | |
| 4 | 0,4951 | 82,19% | 0,5094 | 82,99% | ✔ |
| 5 | 0,4269 | 85,09% | 0,4328 | 84,52% | ✔ |
| 6 | 0,3804 | 86,76% | 0,4048 | 85,46% | ✔ |
| 7 | 0,3472 | 87,79% | 0,5401 | 82,65% | |
| 8 | 0,3230 | 88,62% | 0,3799 | 87,41% | ✔ |
| 9 | 0,2948 | 89,86% | 0,3926 | 86,99% | |
| 10 | 0,2867 | 89,99% | 0,3639 | 87,76% | ✔ |
| 11 | 0,2494 | 91,46% | 0,3139 | 88,69% | ✔ |
| 12 | 0,2397 | 91,65% | 0,2697 | 91,21% | ✔ |
| 13 | 0,2195 | 92,34% | 0,2882 | 90,08% | |
| 14 | 0,2282 | 92,00% | 0,2903 | 90,72% | |
| 15 | 0,2132 | 92,52% | 0,2725 | 89,80% | |
| 16 | 0,1981 | 93,07% | 0,2502 | 91,31% | ✔ |
| 17 | 0,1875 | 93,55% | 0,2923 | 90,18% | |
| 18 | 0,1714 | 93,99% | 0,2183 | 93,11% | ✔ |
| 19 | 0,1758 | 93,62% | 0,2392 | 91,98% | |
| 20 | 0,1654 | 94,24% | 0,2744 | 91,21% | |
| 21 | 0,1583 | 94,44% | 0,2511 | 91,58% | |
| 22 | 0,1617 | 94,22% | 0,2142 | 93,09% | ✔ |
| 23 | 0,1482 | 94,70% | 0,2193 | 92,47% | |
| 24 | 0,1507 | 94,78% | 0,3162 | 90,55% | |
| 25 | 0,1470 | 94,67% | 0,2238 | 92,64% | |
| 26 | 0,1377 | 95,09% | 0,3189 | 90,20% | |
| 27 | 0,1419 | 95,03% | 0,2315 | 92,74% | |
| 28 | 0,1369 | 95,17% | 0,2105 | 93,46% | ✔ |
| **29** | **0,1356** | **95,14%** | **0,1565** | **94,89%** | **✔ MELHOR (pesos selecionados)** |
| 30 | 0,1219 | 95,60% | 0,2171 | 93,29% | |

**Época selecionada: 29** (loss de validação = 0,1565; acurácia de validação = 94,89%). Tempo total: 119,38 min em CPU.

### 5.3 Curvas de loss e acurácia

![Curva de loss — com data augmentation](images/09_aug_curva_loss.png)

![Curva de acurácia — com data augmentation](images/10_aug_curva_acuracia.png)

### 5.4 Avaliação no conjunto de teste (com data augmentation)

| Métrica | Valor |
|:--|--:|
| **Acurácia global** | **94,89%** (3.843 acertos / 207 erros) |
| Precisão macro | 0,9475 |
| Recall macro | 0,9482 |
| **F1-score macro** | **0,9477** |

![Matriz de confusão — com data augmentation](images/11_aug_matriz_confusao.png)

| Real \ Prevista | Annual | Forest | Herb. | Highway | Indust. | Pasture | Perm. | Resid. | River | SeaLake |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **AnnualCrop** | **430** | 0 | 2 | 2 | 0 | 4 | 8 | 0 | 4 | 0 |
| **Forest** | 0 | **445** | 3 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| **HerbaceousVegetation** | 3 | 2 | **405** | 9 | 0 | 5 | 24 | 0 | 2 | 0 |
| **Highway** | 1 | 0 | 4 | **361** | 1 | 0 | 0 | 0 | 8 | 0 |
| **Industrial** | 0 | 0 | 2 | 9 | **359** | 0 | 1 | 4 | 0 | 0 |
| **Pasture** | 5 | 6 | 3 | 0 | 0 | **285** | 0 | 0 | 1 | 0 |
| **PermanentCrop** | 11 | 2 | 9 | 3 | 2 | 3 | **340** | 1 | 4 | 0 |
| **Residential** | 0 | 0 | 1 | 2 | 6 | 0 | 0 | **440** | 1 | 0 |
| **River** | 13 | 2 | 2 | 5 | 0 | 5 | 1 | 0 | **347** | 0 |
| **SeaLake** | 4 | 0 | 2 | 0 | 0 | 5 | 0 | 0 | 8 | **431** |

| Classe | Precisão | Recall | F1-score | Suporte |
|:--|--:|--:|--:|--:|
| AnnualCrop | 0,9208 | 0,9556 | 0,9378 | 450 |
| Forest | 0,9737 | 0,9889 | 0,9813 | 450 |
| HerbaceousVegetation | 0,9353 | 0,9000 | 0,9173 | 450 |
| Highway | 0,9233 | 0,9627 | 0,9426 | 375 |
| Industrial | 0,9755 | 0,9573 | 0,9664 | 375 |
| Pasture | 0,9283 | 0,9500 | 0,9390 | 300 |
| PermanentCrop | 0,9091 | 0,9067 | 0,9079 | 375 |
| Residential | 0,9888 | 0,9778 | 0,9832 | 450 |
| River | 0,9204 | 0,9253 | 0,9229 | 375 |
| SeaLake | 1,0000 | 0,9578 | 0,9784 | 450 |
| **Média macro** | **0,9475** | **0,9482** | **0,9477** | 4.050 |
| Média ponderada | 0,9494 | 0,9489 | 0,9489 | 4.050 |

**Três pares mais confundidos (com data augmentation):**

| # | Par | A → B | B → A | Total de confusões |
|:--:|:--|--:|--:|--:|
| 1 | HerbaceousVegetation ↔ PermanentCrop | 24 | 9 | **33** |
| 2 | AnnualCrop ↔ PermanentCrop | 8 | 11 | **19** |
| 3 | AnnualCrop ↔ River | 4 | 13 | **17** |

![Erros do modelo com data augmentation](images/12_aug_erros.png)

Os erros restantes mudaram de natureza: o modelo agora erra principalmente em imagens em que **o objeto rotulado ocupa uma pequena parte da cena**. Vários exemplos de `River` classificados como `AnnualCrop` mostram um rio ou canal estreito cortando campos agrícolas, de modo que a maior parte dos pixels é, de fato, agricultura. Os erros entre `HerbaceousVegetation` e `PermanentCrop` continuam sendo os mais numerosos, por terem texturas quase idênticas em RGB.

### 5.5 Comparação entre os dois modelos

#### Visão geral

| Aspecto | Sem data augmentation | Com data augmentation |
|:--|--:|--:|
| Época selecionada | 7 | 29 |
| Loss de validação na época selecionada | 0,3144 | 0,1565 |
| Gap de acurácia (treino − val.) na época selecionada | 4,17 p.p. | 0,25 p.p. |
| Gap de acurácia (treino − val.) na época 30 | 8,96 p.p. | 2,31 p.p. |
| Gap médio de acurácia nas 10 últimas épocas | 9,59 p.p. | 2,39 p.p. |
| Gap de loss (val. − treino) na época 30 | 0,528 | 0,095 |
| Gap médio de loss nas 10 últimas épocas | 0,515 | 0,092 |
| Acurácia máxima de treino | 99,83% | 95,60% |
| **Acurácia no teste** | **90,20%** | **94,89%** (+4,69 p.p.) |
| **F1-score macro no teste** | **0,8986** | **0,9477** (+0,0491) |
| Erros no teste | 397 | 207 (−47,9%) |

![Comparação das curvas dos dois modelos](images/13_comparacao_curvas.png)

![Gap entre treino e validação ao longo das épocas](images/14_gap_treino_validacao.png)

#### (a) Distância entre as curvas de treino e validação

Sem data augmentation, as curvas se separam progressivamente: o treino chega a 99,83% de acurácia e loss 0,0063, enquanto a validação estagna em ~90% com loss crescente (gap de loss de 0,53 e de acurácia de ~9 p.p. no final). Com data augmentation, as curvas de treino e validação permanecem **muito próximas** durante todo o treinamento (gap de acurácia de 2,3 p.p. e de loss de 0,095 na época 30), e a validação chega a ficar **em um nível comparável ao treino** em várias épocas (na época 29, 94,89% na validação contra 95,14% no treino). O gap médio das últimas 10 épocas caiu de 9,6 para 2,4 p.p. (≈ −75%). Isso é esperado: como as imagens de treino mudam a cada época, o treino fica mais "difícil" (acurácia máxima de treino de 95,6% contra 99,8%), e a rede não consegue memorizá-las.

#### (b) Época selecionada pela parada antecipada

O modelo base atinge sua melhor loss de validação cedo (**época 7**) e passa as 23 épocas restantes apenas piorando a loss. O modelo com augmentation segue melhorando de forma lenta até a **época 29**, de modo que a seleção ocorreu praticamente no fim do treinamento. Duas leituras:

- O data augmentation **atrasa o ponto de overfitting**: a rede precisa de muito mais épocas para absorver a variabilidade extra, e cada época é mais informativa.
- A melhor época ser a 29 de 30 indica que o modelo **provavelmente ainda não convergiu completamente** e poderia se beneficiar de mais épocas (30 foi o limite fixado pelo enunciado).

> **Ressalva sobre a paciência.** Se a parada antecipada com *paciência = 5* fosse realmente aplicada, o modelo com augmentation teria sido interrompido na **época 27** (a melhor loss até então era a da época 22, 0,2142, seguida de cinco épocas sem melhora: 23–27) e teria **perdido** as melhorias das épocas 28 e 29 (0,2105 e 0,1565). Isso mostra que, com augmentation, a loss de validação é mais ruidosa e a paciência deveria ser maior. Por isso, neste projeto, o critério efetivamente usado em ambos os experimentos foi o do enunciado: **treinar as 30 épocas e restaurar os pesos da menor loss de validação**, o que torna a comparação justa.

#### (c) Acurácia e F1-score macro no teste

| Métrica | Sem DA | Com DA | Variação |
|:--|--:|--:|--:|
| Acurácia | 90,20% | 94,89% | **+4,69 p.p.** |
| Precisão macro | 0,8992 | 0,9475 | +0,0483 |
| Recall macro | 0,9007 | 0,9482 | +0,0475 |
| F1-score macro | 0,8986 | 0,9477 | **+0,0491** |
| Erros | 397 | 207 | **−190 (−47,9%)** |

F1-score por classe:

| Classe | F1 sem DA | F1 com DA | Variação |
|:--|--:|--:|--:|
| AnnualCrop | 0,9032 | 0,9378 | +0,0346 |
| Forest | 0,9642 | 0,9813 | +0,0171 |
| HerbaceousVegetation | 0,8499 | 0,9173 | +0,0674 |
| Highway | 0,8520 | 0,9426 | **+0,0906** |
| Industrial | 0,9187 | 0,9664 | +0,0477 |
| Pasture | 0,8843 | 0,9390 | +0,0547 |
| PermanentCrop | 0,8061 | 0,9079 | **+0,1018** |
| Residential | 0,9523 | 0,9832 | +0,0309 |
| River | 0,8752 | 0,9229 | +0,0477 |
| SeaLake | 0,9799 | 0,9784 | −0,0015 |

![F1-score por classe nos dois modelos](images/15_f1_por_classe.png)

A melhoria foi **generalizada**: nove das dez classes melhoraram. Os maiores ganhos foram nas classes que eram as mais difíceis (`PermanentCrop` +10,2 p.p., `Highway` +9,1 p.p. e `HerbaceousVegetation` +6,7 p.p.). A única exceção é `SeaLake` (−0,15 p.p.), que já estava próxima do teto e cuja diferença equivale a poucas imagens.

#### (d) Desempenho nos pares de classes mais confundidos

| Par | Confusões sem DA | Confusões com DA | Variação |
|:--|--:|--:|--:|
| HerbaceousVegetation ↔ PermanentCrop | 66 | 33 | **−50%** |
| Highway ↔ River | 36 | 13 | **−64%** |
| AnnualCrop ↔ PermanentCrop | 32 | 19 | −41% |
| AnnualCrop ↔ River | 20 | 17 | −15% |
| Residential ↔ Industrial | 31 | 10 | −68% |

- O par mais confundido (`HerbaceousVegetation ↔ PermanentCrop`) teve **metade** das confusões, mas **continua sendo o primeiro** da lista: sua dificuldade é intrínseca (texturas quase idênticas em RGB), e o data augmentation reduz o problema sem eliminá-lo.
- `Highway ↔ River` deixou de estar no top 3 (36 → 13). Faz sentido: rodovias e rios podem aparecer em **qualquer orientação**, e as rotações/espelhamentos forçam a rede a reconhecer a *forma linear* e o *contexto*, em vez de memorizar a posição e a direção dos exemplos de treino.
- Entrou no top 3 o par `AnnualCrop ↔ River` (17 erros), mas ele **também melhorou** em relação ao modelo base (20 → 17). Ele passou a figurar porque os demais pares caíram mais.

### 5.6 Por que essas transformações são adequadas para imagens de satélite?

1. **Invariância à orientação.** Em imagens de satélite (visão vertical, *nadir*), não há um "em cima" ou "embaixo" canônico como em fotografias de objetos do dia a dia. Uma floresta, um talhão agrícola, um rio ou uma área residencial continua sendo da mesma classe se for espelhado ou girado. A orientação da imagem depende apenas da órbita do satélite e do recorte, e não da natureza do terreno.
2. **Preservam o rótulo.** Espelhamentos e rotações não alteram o conteúdo da cena, apenas sua disposição — a classe permanece idêntica. Isso as distingue de transformações que poderiam alterar a semântica (por exemplo, mudanças fortes de cor, que poderiam transformar uma floresta em uma cultura).
3. **Estruturas lineares têm orientação arbitrária.** Rodovias, rios e linhas de plantio aparecem em qualquer ângulo. Sem augmentation, a rede pode associar uma direção específica a uma classe por acaso do conjunto de treino.
4. **Aumentam a diversidade efetiva do treino** sem custo de coleta ou rotulagem: cada imagem passa a gerar 4 combinações de espelhamento (nenhum, horizontal, vertical ou ambos) combinadas com rotações contínuas, o que atua como regularizador e reduz a memorização, conforme evidenciado pelos resultados.

*Cuidado:* diferentemente dos *flips*, a rotação por ângulos que não são múltiplos de 90° gera **bordas sem informação** (os cantos cinza vistos acima, preenchidos com a média). O preenchimento pela média reduz o efeito no Z-score, mas essas bordas **não existem** nas imagens de validação e de teste. Uma alternativa seria usar apenas rotações de 0°/90°/180°/270° (sem bordas); isso não foi testado neste trabalho. Além disso, espelhar uma imagem inverte a direção das sombras, o que tem efeito pequeno a 10 m/pixel.

### 5.7 Por que não aplicar essas transformações à validação e ao teste?

1. **Esses conjuntos devem representar a distribuição real dos dados**, isto é, as imagens como elas são fornecidas no uso real do modelo. A função da validação e do teste é *medir* a generalização, e não treinar. O augmentation é um artifício de treino para regularizar, e não faz parte do problema que o modelo deve resolver.
2. **Reprodutibilidade e comparabilidade.** Como as transformações são aleatórias, aplicá-las na avaliação tornaria as métricas dependentes da semente: a mesma imagem teria resultados diferentes a cada execução. A **loss de validação** é o critério para escolher a época; se ela fosse ruidosa por causa do sorteio das transformações, a seleção dos pesos seria menos confiável. E, para comparar o modelo com e sem augmentation, **ambos precisam ser avaliados exatamente nas mesmas imagens**, sem modificações.
3. **Imagens transformadas não são amostras novas.** Versões rotacionadas ou espelhadas de uma imagem de teste são a mesma informação; avaliá-las repetiria exemplos e daria uma estimativa distorcida (e potencialmente otimista) do desempenho em imagens inéditas. Além disso, as bordas artificiais da rotação introduziriam artefatos que não existem nos dados reais.
4. **Evita contaminar a separação entre treino e avaliação**, mantendo a validação e o teste como medidas honestas de generalização.

(Existe uma técnica diferente, o *test-time augmentation*, em que várias versões transformadas de cada imagem de teste são classificadas e as predições são combinadas. Ela não foi usada aqui e seria um procedimento explícito e determinístico, distinto do augmentation de treino.)

### 5.8 Conclusão

Mantendo a mesma arquitetura e os mesmos hiperparâmetros, o data augmentation (espelhamentos horizontal/vertical e rotações de até ±90°) foi uma regularização muito eficaz neste problema: reduziu o gap treino–validação em ~75%, elevou a acurácia de teste de 90,20% para 94,89% e o F1 macro de 0,8986 para 0,9477, e cortou quase pela metade o número de erros, com ganhos maiores justamente nas classes mais difíceis. O custo foi pequeno (≈ 3% a mais de tempo por época em CPU) e a convergência ficou mais lenta, exigindo muito mais épocas para chegar ao melhor ponto.

---

## Limitações e observações

- **Execução única.** Cada modelo foi treinado uma única vez (semente 42). Não foram feitas repetições com sementes diferentes, então não há intervalo de confiança para as métricas. A diferença de 4,7 p.p. na acurácia é grande em comparação às oscilações observadas entre épocas (±1–3 p.p.), mas os números exatos podem variar em outras execuções ou em outro hardware.
- **Critério de parada.** O treinamento executou as 30 épocas completas e restaurou a melhor época pela loss de validação, conforme o enunciado. O parâmetro `PATIENCE = 5` aparece nas configurações do notebook, mas **não interrompe** o laço de treino; a parada antecipada foi apenas simulada na análise (parada na época 12 no modelo base). Como mostrado na seção 5.5(b), aplicar essa paciência no modelo com augmentation o teria interrompido cedo demais.
- **Modelo com augmentation provavelmente subtreinado.** A melhor época foi a 29 de 30; mais épocas poderiam melhorar ainda mais o resultado.
- **Conjunto de teste usado uma única vez por modelo**, apenas após a seleção dos pesos pela validação; nenhum hiperparâmetro foi ajustado com base no teste.
- **Exemplos de erros** mostrados são os primeiros 12 do conjunto de teste pertencentes aos três pares, e não uma amostra aleatória.
- **Versão RGB.** As 13 bandas do Sentinel-2 (incluindo infravermelho próximo) não foram utilizadas; elas provavelmente ajudariam a separar vegetação, água e solo — justamente nos pares mais confundidos.
- **Normalização:** as estatísticas Z-score foram calculadas apenas no treino e reaplicadas à validação e ao teste, sem vazamento de informação.

---

## Estrutura do repositório e como executar

```
.
├── CNN.ipynb      # código completo (dados, modelo, treino, avaliação, data augmentation)
├── README.md      # este relatório
└── images/        # figuras geradas pelo notebook (e gráficos comparativos)
```

**Execução:**

```bash
pip install torch torchvision scikit-learn matplotlib seaborn pandas numpy
jupyter notebook CNN.ipynb      # ou abrir no Google Colab e executar todas as células
```

O dataset é baixado automaticamente (`datasets.EuroSAT(root="./data", download=True)`). Em CPU, cada treinamento de 30 épocas leva ~2 horas (≈ 230 s por época); em GPU o tempo cai drasticamente. Os gráficos comparativos `13`, `14` e `15` em `images/` foram gerados a partir dos valores impressos nos logs de treinamento e nas tabelas de métricas do notebook.

---

## Referências

- Helber, P.; Bischke, B.; Dengel, A.; Borth, D. **EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.** *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 2019. <https://github.com/phelber/EuroSAT>
- Documentação do PyTorch: <https://pytorch.org/docs/stable/>
- Documentação do torchvision (`datasets.EuroSAT`, `transforms`): <https://pytorch.org/vision/stable/>
