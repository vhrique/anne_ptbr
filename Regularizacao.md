# Regularização do Modelo

No capítulo [](./Generalizacao.md), vimos que uma rede neural pode memorizar o conjunto de treino em vez de aprender padrões que se aplicam a dados novos. **Regularização** é o nome dado ao conjunto de técnicas que diminuem esse problema: elas restringem o modelo, adicionam ruído ao treino ou aumentam os dados, para que o erro em dados novos fique próximo do erro no treino.

Separamos essas técnicas pelo lugar onde elas atuam. Este capítulo trata das técnicas que atuam no **modelo**, isto é, nos pesos e nas ativações: L1 e L2, Dropout e Weight Averaging. O próximo capítulo, [](./Regularizacao_Dados.md), trata das técnicas que atuam nas entradas e nos rótulos.

(l1-l2)=
## Regularização L1 e L2

As regularizações L1 e L2 adicionam à função de perda um termo que penaliza pesos grandes:

$$
\mathcal{L}_{\text{total}}(\mathbf{w}) = \mathcal{L}_{\text{dados}}(\mathbf{w}) + \lambda \, \Omega(\mathbf{w})
$$

O hiperparâmetro $\lambda$ controla a força da penalidade. A ideia é preferir, entre as soluções que explicam bem os dados de treino, as que usam pesos menores. Pesos menores dão funções mais suaves, que mudam menos quando a entrada muda um pouco.

### Regularização L1 (LASSO)

A regularização L1 usa a soma dos valores absolutos dos pesos, $\Omega(\mathbf{w}) = \sum_i |w_i|$. Ela foi proposta para regressão linear com o nome de LASSO {cite:p}`tibshirani1996lasso`. O gradiente da penalidade é $\lambda \, \text{sign}(w_i)$: ele empurra todos os pesos para zero com a mesma força, seja o peso grande ou pequeno. Por isso, a L1 zera muitos pesos e gera modelos **esparsos**. Essa propriedade é útil para selecionar variáveis e para compactar modelos.

### Regularização L2 (Weight Decay)

A regularização L2 usa a soma dos quadrados dos pesos, $\Omega(\mathbf{w}) = \frac{1}{2}\sum_i w_i^2$. Em regressão linear, ela tem o nome de *ridge regression* {cite:p}`hoerl1970ridge`. O gradiente da penalidade é $\lambda w_i$, proporcional ao próprio peso. Com o gradiente descendente e taxa de aprendizado $\eta$, a atualização fica:

$$
w_i \leftarrow (1 - \eta \lambda) \, w_i - \eta \, \frac{\partial \mathcal{L}_{\text{dados}}}{\partial w_i}
$$

A cada passo, o peso é multiplicado por um fator um pouco menor que 1 antes da atualização normal. Por isso, em redes neurais, a regularização L2 tem o nome de *weight decay* {cite:p}`krogh1992weightdecay`. Ao contrário da L1, a L2 encolhe mais os pesos grandes e raramente zera um peso.

Com o gradiente descendente comum, penalidade L2 e weight decay são a mesma coisa. Com otimizadores adaptativos como o Adam, não são: o Adam divide o gradiente da penalidade pela escala dos gradientes, e os pesos com gradientes grandes quase não encolhem. O AdamW resolve isso ao aplicar o weight decay separado do gradiente {cite:p}`loshchilov2019adamw`. Hoje, o AdamW é o otimizador padrão para treinar Transformers.

### L1 e L2 na prática

Para este experimento, usamos uma CNN com o dobro de canais da linha de base (1,4 milhão de parâmetros), sem Dropout e sem normalização:

```{embed} #reg-l1l2-modelo
```

O treino usa SGD com momentum e uma taxa de aprendizado com decaimento cosseno, por 80 épocas. Com SGD, o weight decay do otimizador é igual a uma penalidade L2 na perda. A penalidade L1 entra na perda:

```{embed} #reg-l1l2-treino
```

As curvas abaixo mostram quatro dos seis valores de weight decay testados. A diferença aparece na **perda** de validação.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/l2.json", "metrica": "perda", "series": ["weight decay 0", "weight decay 1e-3", "weight decay 5e-3", "weight decay 1e-2"], "titulo": "Efeito do weight decay (SGD, 5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/l2_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN com seis valores de weight decay. Média de 3 sementes.
:::

E estas são as curvas com quatro valores de $\lambda$ para a penalidade L1:

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/l1.json", "metrica": "perda", "series": ["sem L1", "L1 λ = 1e-5", "L1 λ = 1e-4", "L1 λ = 3e-4"], "titulo": "Efeito da penalidade L1 (SGD, 5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/l1_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN com seis valores de $\lambda$ para a penalidade L1. Média de 3 sementes.
:::

A tabela resume o fim do treino (média de 3 sementes). A coluna ECE (*expected calibration error*) mede a calibração: a diferença média entre a confiança da rede e a sua acurácia real. Quanto menor o ECE, mais a confiança da rede corresponde à realidade.

| Configuração | Treino | Validação | Perda de val. | ECE | Norma L2 dos pesos | Pesos com $\lvert w \rvert < 0{,}001$ |
|---|---|---|---|---|---|---|
| Sem regularização | 100,0% | 60,2% | 2,66 | 0,298 | 19,8 | 5% |
| Weight decay $10^{-4}$ | 100,0% | 60,4% | 2,60 | 0,294 | 19,6 | 5% |
| Weight decay $10^{-3}$ | 100,0% | 60,3% | 2,27 | 0,278 | 17,7 | 6% |
| Weight decay $5 \cdot 10^{-3}$ | 100,0% | 59,9% | 1,73 | 0,232 | 12,5 | 10% |
| Weight decay $10^{-2}$ | 100,0% | 59,5% | 1,56 | 0,204 | 10,1 | 17% |
| L1, $\lambda = 10^{-5}$ | 100,0% | 60,4% | 2,52 | 0,291 | 18,6 | 11% |
| L1, $\lambda = 3 \cdot 10^{-5}$ | 100,0% | 60,5% | 2,31 | 0,278 | 16,7 | 25% |
| L1, $\lambda = 10^{-4}$ | 100,0% | 60,2% | 1,89 | 0,248 | 13,2 | 70% |
| L1, $\lambda = 3 \cdot 10^{-4}$ | 99,4% | 57,0% | 1,98 | 0,258 | 11,2 | 95% |

Três resultados se destacam:

- **A acurácia de validação não melhora.** Em todas as configurações, a rede chega a cerca de 100% no treino, e a validação fica entre 57% e 61%. A L1 e a L2 não fazem a rede aprender padrões que ela não consegue tirar de 5 mil imagens.
- **A perda de validação e a calibração melhoram muito.** Sem regularização, a rede fica cada vez mais confiante nos exemplos de treino, e a perda de validação sobe de cerca de 1,3 para 2,66 com a mesma acurácia: a rede erra com muita confiança. Com weight decay $10^{-2}$, a perda final cai para 1,56 e o ECE cai de 0,298 para 0,204. Pesos menores dão saídas menos extremas e probabilidades mais honestas.
- **A L1 deixa a rede esparsa.** Com $\lambda = 10^{-4}$, 70% dos pesos ficam perto de zero e a validação não muda: a maior parte dos pesos não é necessária. A figura abaixo mostra a distribuição dos pesos da primeira camada densa: a L1 concentra os pesos em zero, e a L2 encolhe todos os pesos. Com $\lambda = 3 \cdot 10^{-4}$, 95% dos pesos ficam perto de zero, e a acurácia começa a cair.

:::{figure} figures/regularizacao/l1_l2_pesos.png
:width: 80%
Distribuição dos pesos da primeira camada densa no fim do treino (semente 0), sem regularização, com weight decay $10^{-2}$ e com L1 ($\lambda = 10^{-4}$). O eixo vertical está em escala logarítmica.
:::

Em uma primeira versão deste experimento, com a CNN da linha de base e o otimizador AdamW, o resultado foi o mesmo: a acurácia de validação não melhorou, e os valores grandes de weight decay causaram *underfitting*. Esse resultado é comum: uma penalidade nos pesos, sozinha, raramente basta para uma rede generalizar com poucos dados. Na prática, o weight decay é usado com valores pequenos e junto com outras técnicas. O seu efeito mais visível é controlar a escala dos pesos e a confiança da rede. O experimento de [grokking](#grokking), no capítulo Generalização e Overfitting, mostra um caso em que o weight decay muda o resultado por completo.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/04_l1_l2.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/04_l1_l2.ipynb)

O notebook treina a CNN com penalidade L1 e com weight decay, mede a calibração, a norma e a esparsidade dos pesos, e gera as curvas acima. Ele também gera um histograma dos pesos com e sem regularização.
:::

(dropout)=
## Dropout

O **Dropout** foi proposto por Hinton e colegas {cite:p}`hinton2012improving` e analisado em detalhe por {cite:t}`srivastava2014dropout`. A ideia é simples: em cada passo de treino, cada neurônio de uma camada é desligado com probabilidade $p$. Um neurônio desligado tem saída zero, então ele não contribui para a camada seguinte nem recebe gradiente nesse passo. Em cada passo, a máscara de neurônios desligados é sorteada outra vez.

A figura abaixo mostra o efeito. Na versão on-line, você pode mudar a probabilidade $p$, sortear novas máscaras e comparar os modos de treino e de inferência.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "dropout-rede", "p": 0.5}
:::

:::{figure} figures/dropout.jpg
:class: hidden
:width: 80%
Dropout: durante o treino, alguns neurônios das camadas ocultas são desligados ao acaso (marcados com X), junto com as suas conexões.
:::

### Por que o Dropout regulariza

Sem Dropout, um neurônio pode depender de que outros neurônios específicos corrijam os seus erros. Essas **coadaptações** funcionam bem nos exemplos de treino, mas generalizam mal. Com Dropout, nenhum neurônio pode contar com a presença de outro, então cada um tem de aprender características úteis por si só.

Há uma segunda interpretação. Uma rede com $n$ neurônios que podem ser desligados contém $2^n$ sub-redes que compartilham os pesos. Cada passo de treino atualiza uma sub-rede diferente. Na inferência, usamos a rede completa, que aproxima a média das previsões de todas essas sub-redes. O Dropout é, assim, uma forma barata de treinar um *ensemble* muito grande {cite:p}`srivastava2014dropout`.

### Dropout invertido

Se desligamos uma fração $p$ dos neurônios no treino e ligamos todos na inferência, a entrada da camada seguinte fica maior na inferência do que no treino. Para evitar essa diferença, as bibliotecas usam o **Dropout invertido**: durante o treino, as saídas que continuam ativas são divididas por $1-p$:

$$
\tilde{\mathbf{h}} = \frac{\mathbf{m} \odot \mathbf{h}}{1-p}, \qquad m_i \sim \text{Bernoulli}(1-p)
$$

Com essa escala, o valor esperado de cada saída não muda, $\mathbb{E}[\tilde{h}_i] = h_i$, e na inferência a camada não faz nada. O código abaixo implementa essa operação:

```{embed} #reg-dropout-manual
```

No PyTorch, essa operação é a camada `nn.Dropout(p)`. Ela só age quando o modelo está em modo de treino (`modelo.train()`). Com `modelo.eval()`, a camada deixa as entradas passarem sem mudança. Esquecer de chamar `modelo.eval()` antes de avaliar o modelo é um erro comum.

### Dropout na prática

Colocamos Dropout no classificador da CNN do [experimento de referência](#overfitting), antes de cada camada densa:

```{embed} #reg-dropout-modelo
```

As curvas abaixo comparam o treino com quatro valores de $p$. Na versão on-line, você pode desmarcar configurações para comparar duas de cada vez.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/dropout.json", "metrica": "acc", "titulo": "Efeito da taxa de Dropout (5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/dropout_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN com Dropout no classificador, para quatro valores de $p$. Média de 3 sementes.
:::

Neste experimento, sem Dropout a rede chega a 100% de acurácia de treino e a cerca de 60% de validação, e a menor perda de validação acontece na época 10. Com $p = 0{,}5$, a acurácia de validação final sobe para cerca de 64%. Com $p = 0{,}7$, ela chega a 65%, a acurácia de treino fica abaixo de 94% e a diferença entre treino e validação cai de 40 para 29 pontos percentuais. Quanto maior o $p$, mais tarde acontece a menor perda de validação (época 51 com $p = 0{,}7$): a regularização atrasa o overfitting.

O valor de $p$ controla a força da regularização. Um valor alto demais deixa poucos neurônios ativos em cada passo, e a rede passa a ter dificuldade até para ajustar o conjunto de treino (*underfitting*). O melhor valor depende do tamanho da rede e da quantidade de dados, e é escolhido com o conjunto de validação.

Algumas recomendações práticas:

- Valores comuns são $p = 0{,}5$ em camadas densas e valores menores, como $0{,}1$ a $0{,}2$, em camadas convolucionais ou na entrada.
- Em camadas convolucionais, os pixels vizinhos de um mapa de características são muito correlacionados, então o Dropout comum tem pouco efeito. Nesses casos, é mais eficaz desligar canais inteiros (`nn.Dropout2d`).
- Redes com Batch Normalization muitas vezes precisam de menos Dropout, mas a combinação ainda pode ajudar (veja o experimento abaixo). Em Transformers, o Dropout é aplicado com valores pequenos ($0{,}1$) nas atenções e nas camadas densas.
- O treino com Dropout precisa de mais épocas, porque cada passo atualiza só uma sub-rede.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/03_dropout.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/03_dropout.ipynb)

O notebook implementa o Dropout invertido à mão, treina a CNN com $p \in \{0; 0{,}2; 0{,}5; 0{,}7\}$ e gera as curvas acima.
:::

### Dropout e normalização juntos

As técnicas de regularização podem ser combinadas. As [camadas de normalização](#normalizacao) também têm um pequeno efeito de regularização. As curvas abaixo comparam a rede sem regularização com Dropout ($p = 0{,}5$), com BatchNorm e com as duas técnicas juntas.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/normalizacao_dropout.json", "metrica": "acc", "titulo": "BatchNorm e Dropout (5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/normalizacao_dropout_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN sem regularização, com Dropout, com BatchNorm e com os dois juntos. Média de 3 sementes.
:::

A combinação tem o melhor resultado: 66,7% de acurácia de validação final, contra 64,4% só com Dropout e 65,2% só com BatchNorm. Ela também tem a menor perda de validação (1,02, na época 30), e a acurácia de treino fica em 98%. Os ganhos não se somam: cada técnica sozinha melhora a validação em 4 a 5 pontos, e as duas juntas, em 7. Mesmo assim, a diferença entre treino e validação continua grande. Com tão poucos dados, a regularização atrasa e reduz o overfitting, mas não substitui [mais dados](#mais-dados).

(weight-averaging)=
## Weight Averaging

Durante o treino com gradiente estocástico, os pesos não param em um ponto: eles oscilam em volta de uma região de perda baixa, porque cada lote dá um gradiente um pouco diferente. A ideia do *weight averaging* é usar, no fim, a **média** dos pesos de vários momentos do treino, em vez dos pesos do último passo. A média fica mais perto do centro da região e é menos sensível ao ruído do último lote. A ideia vem da otimização estocástica clássica, com a média de Polyak {cite:p}`polyak1992averaging`.

As duas formas mais comuns são:

- **EMA (*exponential moving average*):** a cada passo, $\bar{\mathbf{w}} \leftarrow \beta \, \bar{\mathbf{w}} + (1 - \beta) \, \mathbf{w}$, com $\beta$ perto de 1 (por exemplo, 0,999). Os pesos recentes têm mais peso. A EMA é usada no professor do *Mean Teacher* {cite:p}`tarvainen2017meanteacher` e é comum no treino de modelos de difusão e de Transformers de visão.
- **SWA (*stochastic weight averaging*):** depois de uma parte do treino, guarda os pesos no fim de cada época (ou de cada ciclo da taxa de aprendizado) e faz uma média simples. {cite:t}`izmailov2018swa` mostraram que a SWA encontra regiões mais largas da superfície de perda, que generalizam melhor.

A média dos pesos só funciona porque os modelos que entram na média estão na mesma "bacia" da superfície de perda: eles vêm do mesmo treino. A média de duas redes treinadas do zero, com inicializações diferentes, costuma dar uma rede ruim. Uma exceção é o *model soup*, que faz a média de vários modelos ajustados (*fine-tuned*) a partir do mesmo modelo pré-treinado {cite:p}`wortsman2022soups`.

O código abaixo implementa as duas médias. No PyTorch, as duas estão em `torch.optim.swa_utils.AveragedModel`.

```{embed} #reg-wa-medias
```

### Weight averaging na prática

Treinamos a CNN do experimento de referência com flip e recorte aleatório das imagens (veja [](#data-augmentation), no próximo capítulo), por 100 épocas. As três curvas vêm do mesmo treino: os pesos atuais, a EMA ($\beta = 0{,}999$, atualizada a cada passo) e a SWA (média dos pesos no fim de cada época, a partir da época 50). A média não muda o treino, só os pesos usados na avaliação. Antes da época 50, a curva da SWA é igual à dos pesos atuais.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/weight_averaging.json", "metrica": "acc", "titulo": "Pesos atuais, EMA e SWA (5 mil imagens do CIFAR-10, com flip e recorte)"}
:::

:::{figure} figures/regularizacao/weight_averaging_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) dos pesos atuais, da EMA e da SWA no mesmo treino. A linha pontilhada marca o início da SWA. Média de 3 sementes.
:::

| Pesos | Treino (final) | Validação (final) | Perda de val. (final) | Oscilação da val. (últimas 20 épocas) |
|---|---|---|---|---|
| Pesos atuais | 99,0% | 68,1% | 1,63 | 0,25 |
| EMA | 99,4% | 70,0% | 1,16 | 0,09 |
| SWA | 99,4% | 70,0% | 1,23 | 0,04 |

A última coluna é o desvio padrão da acurácia de validação nas últimas 20 épocas, em pontos percentuais. As duas médias ganham cerca de 2 pontos de validação em relação aos pesos atuais, sem nenhum custo de treino a mais. A perda de validação também fica menor, e a acurácia fica de 3 a 6 vezes mais estável de uma época para a outra.

As curvas mostram também um cuidado com a EMA. No início, ela é muito pior que os pesos atuais, porque a média ainda guarda muito dos pesos aleatórios da inicialização: com $\beta = 0{,}999$, a EMA "lembra" cerca dos últimos 1.000 passos, ou 25 épocas neste experimento. Por isso, a EMA só é útil no fim de treinos longos, e algumas implementações começam com um $\beta$ menor e aumentam o $\beta$ aos poucos.

Como as outras técnicas do capítulo, a média dos pesos não resolve a falta de dados: o treino continua perto de 100%. Mas ela é uma das técnicas mais baratas: não muda o modelo nem o treino e quase sempre melhora um pouco o resultado final.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/08_weight_averaging.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/08_weight_averaging.ipynb)

O notebook implementa a EMA e a SWA à mão, treina a CNN com flip e recorte e avalia as três versões dos pesos a cada época.
:::
