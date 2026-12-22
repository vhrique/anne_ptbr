# Regularização pelos Dados

O capítulo [](./Regularizacao.md) mostrou técnicas que atuam nos pesos e nas ativações da rede. Este capítulo trata das técnicas que atuam nos **dados** de treino: nas entradas, com mais dados e *data augmentation*, e nos rótulos, com *label smoothing*. O Mixup, uma das técnicas de *data augmentation*, muda as entradas e os rótulos ao mesmo tempo.

(mais-dados)=
## Mais dados

A forma mais simples de regularizar um modelo é treiná-lo com mais dados. Com mais exemplos, fica mais difícil para a rede memorizar cada um, e os padrões que ela aprende têm de valer para uma parte maior da distribuição. Por isso, o mesmo modelo que sofre overfitting com poucos dados pode generalizar bem com muitos.

O [experimento de referência](#overfitting) usa só 5 mil das 50 mil imagens de treino do CIFAR-10. Com esse tamanho, a rede chega a 100% de acurácia no treino, enquanto a validação para perto de 60%. As técnicas de regularização tentam reduzir essa diferença sem aumentar o conjunto de treino.

Na prática, mais dados nem sempre estão disponíveis: coletar e rotular exemplos custa caro. Há três alternativas comuns:

- **Data Augmentation:** cria versões novas dos exemplos que já existem (próxima seção).
- **Transfer Learning:** começa de um modelo treinado com outro conjunto de dados grande (capítulo [Transfer Learning e Fine-tuning](./Transfer_Learning.ipynb)).
- **Aprendizagem auto-supervisionada:** usa dados sem rótulos, que são mais baratos de coletar.

Mais dados também tem limites. Se os dados novos têm os mesmos atalhos dos dados antigos, o modelo continua a aprender os atalhos (veja [](#shortcut-learning)). A qualidade e a diversidade dos dados importam tanto quanto a quantidade.

(data-augmentation)=
## Data Augmentation

Na seção [](#mais-dados), vimos que mais dados é a forma mais simples de regularizar um modelo. A *data augmentation* cria dados novos a partir dos que já existem: ela aplica a cada exemplo de treino transformações que mudam a entrada, mas não mudam o rótulo. Uma foto de gato espelhada na horizontal continua uma foto de gato. A ideia é antiga: {cite:t}`simard2003bestpractices` já usavam distorções elásticas de dígitos manuscritos para treinar CNNs. A revisão de {cite:t}`shorten2019survey` descreve as principais técnicas para imagens.

A cada época, a rede vê uma versão diferente de cada imagem. Assim, fica muito mais difícil decorar os exemplos de treino, e a rede tem de aprender características que não mudam com as transformações. As transformações escolhidas dizem à rede quais mudanças não importam para a tarefa. Por isso, elas dependem do problema: o flip horizontal é bom para fotos de objetos, mas é ruim para reconhecer letras ou números, em que o espelho muda o significado.

As técnicas mais comuns em imagens são:

- **Flip e recorte aleatório:** espelhar a imagem na horizontal e deslocá-la alguns pixels. São as transformações padrão no CIFAR-10.
- **Mudanças de cor e de geometria:** brilho, contraste, saturação, rotação e escala.
- **Cutout:** apaga um quadrado em uma posição aleatória da imagem, e a rede tem de reconhecer o objeto mesmo com uma parte escondida {cite:p}`devries2017cutout`.
- **Mixup:** mistura duas imagens e os seus rótulos com o mesmo peso $\lambda$, sorteado de uma distribuição Beta: $\tilde{x} = \lambda x_i + (1 - \lambda) x_j$ e $\tilde{y} = \lambda y_i + (1 - \lambda) y_j$ {cite:p}`zhang2018mixup`. Ao contrário das outras técnicas, o Mixup também muda o rótulo.
- **Políticas automáticas:** em vez de escolher as transformações à mão, métodos como o RandAugment sorteiam uma sequência de transformações com uma intensidade comum {cite:p}`cubuk2020randaugment`.

O widget abaixo aplica essas transformações a imagens do CIFAR-10. Clique em "Sortear de novo" para ver outras versões, como acontece em cada época do treino.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "augmentation", "titulo": "Data augmentation em imagens do CIFAR-10"}
:::

:::{figure} figures/regularizacao/augmentation_exemplos.png
:class: hidden
:width: 85%
Seis imagens de treino do CIFAR-10 (primeira linha) e versões aleatórias com flip e recorte, com Cutout e com Mixup.
:::

### Data augmentation na prática

Como os dados do experimento já estão na GPU, as transformações são feitas em lotes de tensores. O código abaixo implementa o flip e o recorte (o mesmo efeito de `RandomHorizontalFlip` e `RandomCrop(32, padding=4)` do `torchvision`), o Cutout e o Mixup:

```{embed} #reg-aug-funcoes
```

Treinamos a CNN do experimento de referência, sem outra regularização, por 100 épocas. As transformações só são aplicadas no treino. As métricas de treino são medidas nas imagens originais.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/data_augmentation.json", "metrica": "acc", "titulo": "Efeito da data augmentation (5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/data_augmentation_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN sem augmentation, com flip e recorte, e com Cutout ou Mixup. Média de 3 sementes.
:::

A data augmentation é a técnica de regularização com o maior efeito nos experimentos do livro:

| Configuração | Treino (final) | Validação (final) | Diferença | Menor perda de val. (época) |
|---|---|---|---|---|
| Sem augmentation | 100,0% | 59,6% | 40,4 | 1,27 (10) |
| Flip + recorte | 98,9% | 67,6% | 31,3 | 1,02 (32) |
| Flip + recorte + Cutout | 96,5% | 67,7% | 28,8 | 1,03 (42) |
| Flip + recorte + Mixup | 93,5% | 70,5% | 23,0 | 0,89 (98) |

Só o flip e o recorte aumentam a acurácia de validação em 8 pontos percentuais, mais do que o Dropout, a normalização ou a L1 e a L2. Com o Mixup, o ganho chega a 11 pontos, e a menor perda de validação acontece quase no fim do treino: a rede quase não tem overfitting em 100 épocas. Neste experimento, o Cutout reduz a diferença entre treino e validação, mas não aumenta a acurácia final.

Mesmo assim, com 70% de validação, a rede ainda está longe de resolver o problema. A data augmentation cria variações das mesmas 5 mil imagens, mas não cria objetos, fundos ou pontos de vista novos. Ela ajuda muito, mas não substitui dados reais.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/06_data_augmentation.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/06_data_augmentation.ipynb)

O notebook implementa o flip, o recorte, o Cutout e o Mixup na GPU, treina a CNN com cada combinação e gera as curvas acima.
:::

(label-smoothing)=
## Label Smoothing

Na classificação, o alvo de cada exemplo costuma ser um vetor *one-hot*: 1 na classe certa e 0 nas outras. Para levar a entropia cruzada a zero, a rede tem de dar probabilidade 1 à classe certa, e isso só acontece quando o logit da classe certa fica infinitamente maior que os outros. Assim, a rede é incentivada a aumentar os logits sem limite e a ficar cada vez mais confiante, também nos exemplos de treino que ela já acerta.

O *label smoothing* troca o alvo one-hot por uma versão suavizada. Com $K$ classes e um parâmetro $\varepsilon$, a classe certa recebe $1 - \varepsilon + \varepsilon/K$, e cada uma das outras recebe $\varepsilon/K$ {cite:p}`szegedy2016rethinking`:

$$
y_k^{\text{LS}} = (1 - \varepsilon) \, y_k + \frac{\varepsilon}{K}
$$

Com esse alvo, a melhor saída possível não é mais uma probabilidade 1, e os logits param de crescer. {cite:t}`muller2019labelsmoothing` mostraram que o label smoothing deixa as redes mais bem calibradas, e que as representações das classes ficam mais compactas e mais separadas.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "label-smoothing", "titulo": "Alvo com label smoothing", "epsilon": 0.1}
:::

No PyTorch, basta o argumento `label_smoothing` da entropia cruzada. A implementação à mão mostra o que ele faz:

```{embed} #reg-ls-perda
```

### Label smoothing na prática

Treinamos a CNN do experimento de referência com quatro valores de $\varepsilon$. O label smoothing só muda a perda do treino. Para comparar as configurações, a perda de validação usa sempre a entropia cruzada comum, com alvos one-hot.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/label_smoothing.json", "metrica": "perda", "titulo": "Efeito do label smoothing (5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/label_smoothing_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN com quatro valores de $\varepsilon$. Média de 3 sementes.
:::

A tabela resume o fim do treino (média de 3 sementes). As duas últimas colunas mostram a confiança média da rede (a maior probabilidade da saída) nas imagens de validação que ela acerta e nas que ela erra.

| Configuração | Treino | Validação | Perda de val. | ECE | Confiança nos acertos | Confiança nos erros |
|---|---|---|---|---|---|---|
| $\varepsilon = 0$ | 100,0% | 60,2% | 3,37 | 0,319 | 95% | 87% |
| $\varepsilon = 0{,}05$ | 100,0% | 59,0% | 1,34 | 0,047 | 72% | 51% |
| $\varepsilon = 0{,}1$ | 100,0% | 59,3% | 1,31 | 0,028 | 66% | 45% |
| $\varepsilon = 0{,}2$ | 100,0% | 60,4% | 1,32 | 0,110 | 57% | 38% |

O resultado é parecido com o da L2, mas muito mais forte. A acurácia de validação quase não muda (de 59% a 60%), e a rede continua a acertar 100% do treino. Mas, sem label smoothing, a rede erra com 87% de confiança em média, e a perda de validação sobe para 3,37. Com $\varepsilon = 0{,}1$, a perda de validação final cai para 1,31 e o ECE cai de 0,319 para 0,028: a confiança da rede passa a corresponder à sua acurácia real. Com $\varepsilon = 0{,}2$, a rede fica confiante de menos, e o ECE volta a subir.

A figura abaixo mostra a distribuição da confiança nas imagens de validação. Sem label smoothing, a maior parte das previsões tem confiança perto de 100%, mesmo com só 60% de acertos.

:::{figure} figures/regularizacao/label_smoothing_confianca.png
:width: 80%
Distribuição da confiança das previsões nas imagens de validação (semente 0), para quatro valores de $\varepsilon$.
:::

Em aplicações em que a probabilidade da saída é usada para decidir, por exemplo, para rejeitar casos incertos, a calibração é tão importante quanto a acurácia. Mas o label smoothing também tem custos: ele apaga parte da informação sobre quais classes são parecidas, o que prejudica a destilação de conhecimento para um modelo menor {cite:p}`muller2019labelsmoothing`. Valores comuns são $\varepsilon = 0{,}1$ em classificação de imagens e em tradução automática.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/07_label_smoothing.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/07_label_smoothing.ipynb)

O notebook implementa o label smoothing à mão, treina a CNN com quatro valores de $\varepsilon$, mede a calibração e gera as figuras acima.
:::
