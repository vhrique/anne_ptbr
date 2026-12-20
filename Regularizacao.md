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
A regra "pare quando a validação piorar" funciona na maioria dos casos, mas há exceções. No fenômeno chamado *grokking*, uma rede treinada em tarefas algorítmicas pequenas, como a soma modular, chega a 100% de acurácia de treino e fica muitas épocas sem generalizar. Depois de milhares de passos a mais, a acurácia de validação sobe de repente para perto de 100% {cite:p}`power2022grokking`. Nesses experimentos, o *weight decay* foi o fator que mais acelerou a generalização. Um efeito parecido aparece no *double descent*: quando aumentamos o tamanho do modelo ou o número de épocas, o erro de teste pode piorar e depois melhorar outra vez {cite:p}`nakkiran2019double`. Esses resultados mostram que a relação entre overfitting e generalização em redes profundas ainda não é totalmente entendida. A seção [](#grokking) mostra um experimento de grokking.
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

Em uma primeira versão deste experimento, com a CNN da linha de base e o otimizador AdamW, o resultado foi o mesmo: a acurácia de validação não melhorou, e os valores grandes de weight decay causaram *underfitting*. Esse resultado é comum: uma penalidade nos pesos, sozinha, raramente basta para uma rede generalizar com poucos dados. Na prática, o weight decay é usado com valores pequenos e junto com outras técnicas. O seu efeito mais visível é controlar a escala dos pesos e a confiança da rede. A próxima seção mostra um caso em que o weight decay muda o resultado por completo.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/04_l1_l2.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/04_l1_l2.ipynb)

O notebook treina a CNN com penalidade L1 e com weight decay, mede a calibração, a norma e a esparsidade dos pesos, e gera as curvas acima. Ele também gera um histograma dos pesos com e sem regularização.
:::

(grokking)=
### Weight decay e grokking

No quadro "Generalização tardia", no início do capítulo, vimos que uma rede pode generalizar muito depois de decorar o treino. Para ver isso acontecer, usamos a tarefa do artigo original {cite:p}`power2022grokking`: a soma módulo 97. A rede recebe dois números $a$ e $b$ e deve prever $(a + b) \bmod 97$. Usamos 30% dos 9.409 pares possíveis para treino e o resto para validação. A rede só acerta a validação se aprender a regra da soma, porque ela nunca vê esses pares no treino.

```{embed} #reg-grok-dados
```

O modelo é um Transformer de uma camada, treinado com AdamW e o lote completo, por 30 mil passos. Comparamos três valores de weight decay. O eixo horizontal está em escala logarítmica.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/regularizacao/grokking.json", "metrica": "acc", "titulo": "Grokking na soma módulo 97"}
:::

:::{figure} figures/regularizacao/grokking_curvas.png
:class: hidden
:width: 100%
Acurácia de treino (tracejada) e de validação (contínua) de um Transformer de uma camada na soma módulo 97, para três valores de weight decay. Média de 3 sementes. O eixo horizontal está em escala logarítmica.
:::

Nas três configurações, a rede decora o treino em cerca de 200 passos e a acurácia de validação para perto de 30%. Sem weight decay, ou com weight decay 0,3, a validação fica perto de 30% até o fim dos 30 mil passos. Com weight decay 1, a acurácia de validação começa a subir perto do passo 8 mil e passa de 99% perto do passo 14 mil: cerca de 70 vezes depois de a rede decorar o treino. No fim, uma das sementes tem uma queda súbita, e a média da validação cai para 97%. Quedas desse tipo também aparecem na acurácia de treino das configurações com weight decay.

Uma explicação comum é a seguinte. Há muitas formas de acertar o treino. Decorar os pares exige pesos grandes, e uma solução que usa a estrutura da soma modular exige pesos menores. O weight decay puxa a rede, aos poucos, da primeira solução para a segunda. Esse experimento mostra também por que a parada antecipada pode enganar: aqui, ela pararia o treino perto do passo 200, muito antes da generalização.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/05_grokking.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/05_grokking.ipynb)

O notebook treina o Transformer na soma modular com três valores de weight decay e gera as curvas acima. Em uma GPU, ele leva cerca de 1 hora; para um teste rápido, use menos passos ou uma semente só.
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

(mais-dados)=
## Mais dados

A forma mais simples de regularizar um modelo é treiná-lo com mais dados. Com mais exemplos, fica mais difícil para a rede memorizar cada um, e os padrões que ela aprende têm de valer para uma parte maior da distribuição. Por isso, o mesmo modelo que sofre overfitting com poucos dados pode generalizar bem com muitos.

O experimento de referência deste capítulo usa só 5 mil das 50 mil imagens de treino do CIFAR-10. Com esse tamanho, a rede chega a 100% de acurácia no treino, enquanto a validação para perto de 60%. Todas as técnicas deste capítulo tentam reduzir essa diferença sem aumentar o conjunto de treino.

Na prática, mais dados nem sempre estão disponíveis: coletar e rotular exemplos custa caro. Há três alternativas comuns:

- **Data Augmentation:** cria versões novas dos exemplos que já existem (próxima seção).
- **Transfer Learning:** começa de um modelo treinado com outro conjunto de dados grande (capítulo de Transfer Learning).
- **Aprendizagem auto-supervisionada:** usa dados sem rótulos, que são mais baratos de coletar.

Mais dados também tem limites. Se os dados novos têm os mesmos atalhos dos dados antigos, o modelo continua a aprender os atalhos (veja shortcut learning, acima). A qualidade e a diversidade dos dados importam tanto quanto a quantidade.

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

A data augmentation é a técnica com o maior efeito neste capítulo:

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

Treinamos a CNN do experimento de referência com o flip e o recorte da seção anterior, por 100 épocas. As três curvas vêm do mesmo treino: os pesos atuais, a EMA ($\beta = 0{,}999$, atualizada a cada passo) e a SWA (média dos pesos no fim de cada época, a partir da época 50). A média não muda o treino, só os pesos usados na avaliação. Antes da época 50, a curva da SWA é igual à dos pesos atuais.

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


## Resumo do capítulo

A tabela abaixo junta os resultados dos experimentos do capítulo. Todos usam as mesmas 5 mil imagens do CIFAR-10 e a mesma validação, mas o número de épocas e alguns detalhes mudam de um experimento para o outro. Por isso, a tabela serve para comparar ordens de grandeza, não para escolher um vencedor.

| Técnica | Acurácia de validação (final) | Efeito principal |
|---|---|---|
| Sem regularização | 60% | Referência: 100% no treino e overfitting depois da época 10 |
| Dropout ($p = 0{,}7$) | 65% | Atrasa o overfitting |
| BatchNorm | 65% | Treino mais estável |
| BatchNorm + Dropout | 67% | Os ganhos se somam em parte |
| L1 e L2 | 57% a 60% | Perda de validação e calibração melhores, pesos esparsos (L1) |
| Label smoothing | 59% a 60% | Calibração muito melhor |
| Flip + recorte | 68% | O maior ganho de uma técnica sozinha |
| Flip + recorte + Mixup | 70% | Quase sem overfitting em 100 épocas |
| Flip + recorte + EMA ou SWA | 70% | Ganho sem custo de treino; curvas mais estáveis |

Três lições aparecem em todos os experimentos. Primeiro, as técnicas que mudam os **dados** (data augmentation) ajudam mais que as que mudam os pesos ou a perda. Segundo, uma técnica pode melhorar muito a calibração ou a estabilidade sem mudar a acurácia, por isso vale medir mais de uma métrica. Terceiro, com poucos dados, nenhuma regularização chega perto do que mais dados reais dariam: elas reduzem o overfitting, mas não criam informação que não está no conjunto de treino.
