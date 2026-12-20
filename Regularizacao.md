# Regularização de Redes Neurais

Uma rede neural moderna tem muitos parâmetros, muitas vezes mais do que o número de exemplos de treino. Com essa capacidade, a rede pode memorizar o conjunto de treino em vez de aprender padrões que se aplicam a dados novos. **Regularização** é o nome dado ao conjunto de técnicas que diminuem esse problema: elas restringem o modelo, adicionam ruído ao treino ou aumentam os dados, para que o erro em dados novos fique próximo do erro no treino.

Este capítulo tem um formato diferente. Cada seção tem o texto, um **widget interativo** que mostra a intuição, **trechos curtos de código** e um **notebook completo** que você pode executar no Google Colab. Os gráficos interativos usam resultados reais, gerados pelos mesmos notebooks.

(overfitting)=
## Overfitting e generalização

O objetivo do treino é **generalizar**: ter um erro baixo em exemplos que a rede não viu. Durante o treino, só podemos medir o erro no conjunto de treino. Por isso, separamos um **conjunto de validação**, que não é usado para atualizar os pesos, e medimos o erro nele ao longo do treino.

No início do treino, o erro de treino e o erro de validação diminuem juntos. Depois de algumas épocas, a rede começa a ajustar detalhes que só existem nos exemplos de treino, como ruído e particularidades de cada imagem. O erro de treino continua a diminuir, mas o erro de validação para de diminuir e depois aumenta. Esse comportamento é o **overfitting** (sobreajuste). A diferença entre o desempenho de treino e o de validação é a **lacuna de generalização**.

Redes profundas conseguem memorizar conjuntos de treino inteiros, mesmo quando os rótulos são aleatórios {cite:p}`zhang2017rethinking`. Assim, o número de parâmetros sozinho não explica quando uma rede generaliza bem. Na prática, controlamos o overfitting com as técnicas deste capítulo e acompanhamos sempre as curvas de treino e de validação.

### Um experimento de referência

Para ver o overfitting acontecer, treinamos uma CNN pequena com apenas 5 mil imagens do CIFAR-10 {cite:p}`krizhevsky2009cifar` (500 por classe) e usamos as 10 mil imagens de teste como validação. A rede tem cerca de 620 mil parâmetros, mais de 100 vezes o número de imagens de treino, e não usa nenhuma regularização. O conjunto de treino é pequeno de propósito: com poucos dados, o overfitting aparece mais cedo e fica mais fácil de ver (veja [](#mais-dados)).

```{embed} #reg-modelo
```

As curvas abaixo mostram o resultado real deste treino, com a média de 3 sementes. Na versão on-line do livro, o gráfico é interativo: passe o cursor sobre ele para ver os valores de cada época e troque entre perda e acurácia.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/baseline.json", "titulo": "Treino sem regularização: 5 mil imagens do CIFAR-10"}
:::

:::{figure} figures/regularizacao/baseline_curvas.png
:class: hidden
:width: 100%
Perda e acurácia de treino (tracejado) e de validação (contínuo) da CNN sem regularização, com a média de 3 sementes. A linha pontilhada marca a época com a menor perda de validação.
:::

Note três pontos nas curvas:

1. A acurácia de treino chega perto de 100%: a rede memoriza o conjunto de treino.
2. A perda de validação atinge um mínimo nas primeiras épocas e depois aumenta, enquanto a perda de treino continua a diminuir.
3. A acurácia de validação para de melhorar muito antes do fim do treino.

Uma solução simples é parar o treino na época com a menor perda de validação (*early stopping*). As outras técnicas deste capítulo atacam a causa do problema: elas reduzem a lacuna de generalização em vez de só interromper o treino.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/01_baseline.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/01_baseline.ipynb)

O notebook carrega os dados, treina a rede com 3 sementes e gera as curvas acima. Os outros notebooks do capítulo usam a mesma linha de base.
:::

:::{note} Generalização tardia
A regra "pare quando a validação piorar" funciona na maioria dos casos, mas há exceções. No fenômeno chamado *grokking*, uma rede treinada em tarefas algorítmicas pequenas, como a soma modular, chega a 100% de acurácia de treino e fica muitas épocas sem generalizar. Depois de milhares de passos a mais, a acurácia de validação sobe de repente para perto de 100% {cite:p}`power2022grokking`. Nesses experimentos, o *weight decay* foi o fator que mais acelerou a generalização. Um efeito parecido aparece no *double descent*: quando aumentamos o tamanho do modelo ou o número de épocas, o erro de teste pode piorar e depois melhorar outra vez {cite:p}`nakkiran2019double`. Esses resultados mostram que a relação entre overfitting e generalização em redes profundas ainda não é totalmente entendida.
:::

### Shortcut learning

Um erro de validação baixo também não garante que a rede aprendeu a regra que queríamos. Às vezes, a rede aprende um **atalho**: uma regra simples que funciona nos dados de treino e de validação, mas que não é a regra desejada. Esse comportamento é chamado de *shortcut learning* {cite:p}`geirhos2020shortcut`.

Um exemplo clássico: um classificador de animais reconhece vacas pelo pasto verde ao fundo, e não pela forma do animal. Se quase todas as fotos de vacas do conjunto de dados têm pasto ao fundo, o atalho funciona no treino e na validação. Mas uma vaca numa praia é classificada errado. Outros atalhos comuns são marcas d'água, a textura em vez da forma dos objetos e, em imagens médicas, marcas do hospital ou do equipamento que fez a imagem.

:::{figure} figures/regularizacao/shortcut_learning.png
:width: 100%
Ilustração de *shortcut learning* com dados sintéticos. No treino, a característica desejada (eixo vertical) e um atalho (eixo horizontal) separam as classes igualmente bem, e a rede aprende a regra mais simples, que usa o atalho. Fora da distribuição de treino, o atalho não vale mais e a rede erra.
:::

A diferença em relação ao overfitting é importante:

- No **overfitting**, a rede memoriza detalhes do treino e erra em dados da mesma distribuição. O erro aparece no conjunto de validação.
- No **shortcut learning**, a rede generaliza bem para dados da mesma distribuição, mas erra quando a distribuição muda. O erro **não** aparece no conjunto de validação comum.

Por isso, as técnicas clássicas de regularização, como o Dropout e a penalidade L2, não resolvem o shortcut learning. As defesas mais úteis são testar o modelo com dados de outra distribuição, aumentar a diversidade dos dados (por exemplo, com *data augmentation* que muda o fundo ou a cor) e verificar quais partes da entrada a rede usa para decidir. O capítulo de Adaptação de Domínio trata da mudança de distribuição em mais detalhe.

(normalizacao)=
## Camadas de Normalização

Camadas de normalização surgiram para estabilizar e acelerar o treinamento de redes profundas. Nas primeiras CNNs, era comum o uso de Local Response Normalization (LRN), que normalizava a ativação de um neurônio considerando seus vizinhos próximos, inspirada em mecanismos biológicos de inibição lateral. Mais tarde, a técnica de Batch Normalization (BatchNorm) se tornou dominante, pois normaliza as ativações de cada camada em um mini-batch, reduzindo o internal covariate shift e permitindo taxas de aprendizado maiores e convergência mais estável.

Todas as camadas de normalização fazem a mesma operação: subtraem uma média $\mu$, dividem por um desvio padrão $\sigma$ e aplicam uma escala $\gamma$ e um deslocamento $\beta$ que são aprendidos:

$$
\hat{x} = \gamma \, \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

A diferença entre elas é **sobre quais valores** a média e a variância são calculadas. A figura abaixo compara as quatro normalizações mais usadas para um tensor de ativações com $N$ amostras, $C$ canais e $H \times W$ posições.

:::{figure} figures/regularizacao/norm_comparacao.png
:width: 100%
Valores usados para calcular uma média e uma variância (em azul) em cada tipo de normalização.
:::

### Local Response Normalization

A Local Response Normalization (LRN) é uma técnica de normalização usada em redes neurais convolucionais, introduzida pela primeira vez na AlexNet {cite:p}`krizhevsky2012imagenet`. Inspirada pela inibição lateral em neurônios biológicos, a LRN normaliza a ativação de um neurônio considerando a resposta de seus neurônios vizinhos dentro de uma pequena região. Isso ajuda a destacar ativações mais fortes e suprimir as mais fracas, promovendo uma competição entre neurônios e melhorando a generalização da rede. Embora tenha sido popular em arquiteturas antigas, como AlexNet e GoogLeNet, o LRN foi substituído por métodos mais modernos, como o Batch Normalization.

:::{figure} figures/regularizacao/norm_lrnorm.png
:width: 55%
Local Response Normalization: para uma amostra e uma posição, a ativação de um canal é normalizada pelos canais vizinhos.
:::

### Batch Normalization

Batch Normalization (BN), introduzido por Ioffe e Szegedy em 2015 {cite:p}`ioffe2015batch`, é uma técnica que normaliza as ativações de uma camada neural para cada mini-lote durante o treinamento. O principal objetivo do Batch Normalization é mitigar o problema do deslocamento interno da covariância, que ocorre quando as distribuições das ativações mudam de forma significativa entre as camadas durante o treinamento, dificultando a convergência. Ao normalizar as ativações de cada mini-lote com base na média e na variância, o BN estabiliza e acelera o treinamento, permitindo o uso de taxas de aprendizado maiores. Além disso, o BN atua como uma forma de regularização, reduzindo a necessidade de técnicas como o Dropout, e facilita o treinamento de redes neurais mais profundas. Essa técnica foi amplamente adotada em arquiteturas modernas, como a ResNet, e se tornou um componente padrão na maioria das redes neurais convolucionais.

:::{figure} figures/regularizacao/norm_batchnorm.png
:width: 55%
Batch Normalization: para cada canal, a média e a variância são calculadas com todas as amostras do lote e todas as posições.
:::

### Layer Normalization

Por outro lado, a Layer Normalization (LayerNorm) normaliza cada amostra de forma independente, sem depender de outras amostras no lote, preservando assim as dependências temporais e contextuais dentro das sequências.
A LayerNorm foi introduzida em 2016, por Jimmy Lei Ba, Jamie Ryan Kiros e Geoffrey Hinton {cite:p}`ba2016layer`. A técnica foi desenvolvida para normalizar as ativações das camadas de redes neurais recorrentes de forma independente em cada amostra, ao invés de calcular as estatísticas em lotes de dados como no Batch Normalization.

:::{figure} figures/regularizacao/norm_layernorm.png
:width: 55%
Layer Normalization: para cada amostra, a média e a variância são calculadas com todos os canais e posições.
:::

### Outras camadas de Normalização

Além da BatchNorm, outras normalizações foram propostas para lidar com diferentes cenários. A Instance Normalization (InstanceNorm) {cite:p}`ulyanov2016instance` normaliza cada canal de cada amostra separadamente, sem considerar estatísticas do batch, o que a tornou popular em aplicações de visão computacional como style transfer. A Group Normalization (GroupNorm) {cite:p}`wu2018group` divide os canais em grupos e normaliza dentro de cada grupo, funcionando bem mesmo com batches muito pequenos, o que a torna útil em tarefas de visão de alta resolução em que limitações de memória restringem o tamanho do batch.

:::{figure} figures/regularizacao/norm_instancenorm.png
:width: 48%
Instance Normalization: uma amostra e um canal.
:::

:::{figure} figures/regularizacao/norm_groupnorm.png
:width: 48%
Group Normalization: uma amostra e um grupo de canais.
:::

Por fim, a RMSNorm {cite:p}`zhang2019rmsnorm` simplifica a LayerNorm: ela só divide as ativações pela raiz da média dos quadrados, sem subtrair a média. A RMSNorm é comum em modelos de linguagem grandes.

### Normalização na prática

Para ver o efeito da normalização, colocamos uma camada de normalização depois de cada convolução da CNN do experimento de referência. Em uma camada convolucional, a LayerNorm é uma GroupNorm com um só grupo:

```{embed} #reg-norm-modelo
```

As curvas abaixo comparam a rede sem normalização com as versões com BatchNorm, LayerNorm e GroupNorm (8 grupos), com os mesmos dados e o mesmo otimizador.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/normalizacao.json", "metrica": "acc", "titulo": "Efeito da normalização (5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/regularizacao/normalizacao_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN sem normalização e com BatchNorm, LayerNorm e GroupNorm. Média de 3 sementes.
:::

Neste experimento, as três normalizações aumentam a acurácia de validação final de cerca de 60% para 64% (LayerNorm e GroupNorm) e 65% (BatchNorm). A maior diferença está na perda de validação: sem normalização, ela sobe de 1,26 para 3,30 depois da época 10, porque a rede fica cada vez mais confiante nos erros. Com normalização, ela sobe só até cerca de 1,8.

Mas a normalização não elimina o overfitting. Todas as versões chegam a 100% de acurácia de treino perto da época 20, e a diferença entre treino e validação continua acima de 30 pontos percentuais. A normalização deixa o treino mais estável, mas com só 5 mil imagens ela não resolve a generalização. A BatchNorm tem um pequeno efeito a mais, porque as estatísticas de cada lote adicionam ruído ao treino; a LayerNorm e a GroupNorm não dependem do lote e não têm esse ruído.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/02_normalizacao.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/02_normalizacao.ipynb)

O notebook treina a CNN sem normalização e com BatchNorm, LayerNorm e GroupNorm, e gera as curvas acima. Ele também gera o experimento que combina BatchNorm e Dropout, na seção [](#dropout).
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

Colocamos Dropout no classificador da CNN do experimento de referência, antes de cada camada densa:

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

As técnicas de regularização podem ser combinadas. As curvas abaixo comparam a rede sem regularização com Dropout ($p = 0{,}5$), com BatchNorm e com as duas técnicas juntas.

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

## Regularização L1 e L2

:::{note} Seção em construção
Esta seção será escrita no mesmo formato das seções anteriores.
:::

### Regularização L1 (LASSO)

### Regularização L2 (Weight Decay)

## Label Smoothing

:::{note} Seção em construção
:::

(mais-dados)=
## Mais dados

A forma mais simples de regularizar um modelo é treiná-lo com mais dados. Com mais exemplos, fica mais difícil para a rede memorizar cada um, e os padrões que ela aprende têm de valer para uma parte maior da distribuição. Por isso, o mesmo modelo que sofre overfitting com poucos dados pode generalizar bem com muitos.

O experimento de referência deste capítulo usa só 5 mil das 50 mil imagens de treino do CIFAR-10. Com esse tamanho, a rede chega a 100% de acurácia no treino, enquanto a validação para perto de 60%. Todas as técnicas deste capítulo tentam reduzir essa diferença sem aumentar o conjunto de treino.

Na prática, mais dados nem sempre estão disponíveis: coletar e rotular exemplos custa caro. Há três alternativas comuns:

- **Data Augmentation:** cria versões novas dos exemplos que já existem (próxima seção).
- **Transfer Learning:** começa de um modelo treinado com outro conjunto de dados grande (capítulo de Transfer Learning).
- **Aprendizagem auto-supervisionada:** usa dados sem rótulos, que são mais baratos de coletar.

Mais dados também tem limites. Se os dados novos têm os mesmos atalhos dos dados antigos, o modelo continua a aprender os atalhos (veja shortcut learning, acima). A qualidade e a diversidade dos dados importam tanto quanto a quantidade.

## Data Augmentation

:::{note} Seção em construção
:::

## Weight Averaging

:::{note} Seção em construção
:::
