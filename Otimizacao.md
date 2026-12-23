# Algoritmos de Otimização

O capítulo [](./Backpropagation.ipynb) mostrou como calcular o gradiente da perda em relação a cada peso da rede. O gradiente diz em que direção a perda aumenta mais depressa, mas não diz qual passo dar. Essa decisão é do **otimizador**. Todos os otimizadores deste capítulo têm a mesma forma: a cada passo $t$, eles calculam uma direção de atualização $\mathbf{u}_t$ a partir dos gradientes e movem os pesos nessa direção, com um tamanho controlado pela **taxa de aprendizado** $\eta$:

$$
\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \, \mathbf{u}_t
$$

A diferença entre os otimizadores está no cálculo de $\mathbf{u}_t$. O capítulo segue a ordem histórica: o gradiente descendente estocástico (SGD), o Momentum, os métodos com taxa adaptativa (AdaGrad, RMSProp e Adam), o AdamW e o Muon. Cada um resolve um problema do anterior. O capítulo [](./Learning_Rate_Schedules.md) trata de como mudar $\eta$ ao longo do treino.

Como nos outros capítulos desta parte, cada seção tem um **widget interativo**, **trechos curtos de código** e um **notebook completo** que você pode executar no Google Colab.

(sgd)=
## Gradiente descendente estocástico

O **gradiente descendente**, proposto por Cauchy em 1847 {cite:p}`cauchy1847methode`, usa o próprio gradiente como direção, $\mathbf{u}_t = \nabla \mathcal{L}(\mathbf{w}_t)$. Em redes neurais, a perda é uma média sobre os exemplos de treino. Há três formas de calcular o gradiente:

- **Batch** (lote completo): o gradiente usa todos os exemplos de treino. Cada passo é exato, mas caro, e o conjunto inteiro tem de passar pela rede antes de cada atualização.
- **Estocástico** (SGD): o gradiente usa um só exemplo, escolhido ao acaso {cite:p}`robbins1951stochastic`. Cada passo é barato, mas o gradiente tem muito ruído.
- **Mini-batch**: o gradiente usa um lote pequeno de exemplos, por exemplo 32 a 512. É o meio-termo usado na prática: o ruído é menor do que com um exemplo, e a GPU processa o lote em paralelo.

Na prática, o nome SGD é usado para o gradiente descendente com mini-batch. O ruído do mini-batch não é só um defeito: ele ajuda a rede a sair de regiões ruins da superfície de perda e tem um efeito de regularização.

```{embed} #otm-sgd
```

No PyTorch, o SGD é `torch.optim.SGD(modelo.parameters(), lr=0.1)`.

### O problema da ravina

A taxa de aprendizado tem um limite. Se $\eta$ é grande demais para a direção de maior curvatura da perda, os pesos oscilam de um lado para o outro e o treino diverge. Se a curvatura é muito diferente em direções diferentes, como no fundo de uma **ravina**, a taxa que é segura para a direção mais curva é pequena demais para a direção mais plana. O SGD avança depressa na direção curva e muito devagar na direção plana. Esse problema é comum em redes neurais: a superfície de perda tem direções com curvaturas que diferem em várias ordens de grandeza.

O widget abaixo mostra o caminho de quatro otimizadores em duas funções de duas variáveis: uma ravina, em que a curvatura numa direção é 20 vezes maior do que na outra, e a função de Rosenbrock, que tem um vale estreito e curvo. Na versão on-line, você pode mudar a taxa de aprendizado, o número de passos e o ruído do gradiente, que imita o ruído do mini-batch. Experimente aumentar $\eta$ até o SGD divergir.

:::{anywidget} ./widgets/otimizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "trajetorias", "funcao": "ravina", "titulo": "Caminho dos otimizadores"}
:::

:::{figure} figures/otimizacao/trajetorias.png
:class: hidden
:width: 100%
Caminho do SGD, do Momentum, do RMSProp e do Adam a partir do ponto preto. Na ravina (esquerda), todos usam $\eta = 0{,}1$. No Rosenbrock (direita), cada um usa uma taxa boa para ele. A cruz marca o mínimo.
:::

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/01_trajetorias.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/01_trajetorias.ipynb)

O notebook implementa o SGD, o Momentum, o RMSProp, o Adam e o AdamW com NumPy e gera a figura acima. Ele não precisa de GPU.
:::

(momentum)=
## Momentum

O **Momentum** foi proposto por Polyak em 1964 {cite:p}`polyak1964momentum` e se tornou essencial para treinar redes profundas com SGD {cite:p}`sutskever2013importance`. A ideia é usar uma média dos gradientes passados como direção, em vez do gradiente atual:

$$
\mathbf{v}_t = \beta \, \mathbf{v}_{t-1} + \nabla \mathcal{L}(\mathbf{w}_t), \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta \, \mathbf{v}_t
$$

O coeficiente $\beta$, em geral $0{,}9$, controla a memória: cada gradiente continua a contribuir para os passos seguintes, com um peso que diminui a cada passo. É como uma bola que rola numa superfície: ela ganha velocidade nas direções em que os gradientes apontam sempre para o mesmo lado e perde velocidade nas direções em que eles mudam de sinal. Na ravina, as oscilações na direção curva se cancelam, e o movimento na direção plana se acumula. Com $\beta = 0{,}9$, o passo numa direção constante fica até 10 vezes maior do que o do SGD.

```{embed} #otm-momentum
```

O **momentum de Nesterov** {cite:p}`nesterov1983method` calcula o gradiente no ponto para onde o momentum vai levar os pesos, e não no ponto atual. Essa "olhada à frente" corrige o passo antes de ele passar do mínimo. No PyTorch, as duas versões são `torch.optim.SGD(..., momentum=0.9)` e `torch.optim.SGD(..., momentum=0.9, nesterov=True)`. O SGD com momentum continua a ser um otimizador forte para redes convolucionais.

(rmsprop)=
## Taxas adaptativas: AdaGrad e RMSProp

O Momentum ainda usa a mesma taxa de aprendizado para todos os pesos. Mas os gradientes de pesos diferentes têm escalas muito diferentes: os pesos de uma camada com ativações grandes, ou os *embeddings* de palavras raras, por exemplo. Os métodos **adaptativos** dão a cada peso a sua própria taxa, que depende do tamanho dos seus gradientes.

O **AdaGrad** {cite:p}`duchi2011adagrad` divide o gradiente de cada peso pela raiz da soma de todos os seus gradientes ao quadrado. Pesos com gradientes grandes recebem passos menores, e pesos com gradientes pequenos ou raros recebem passos maiores. O problema é que a soma só cresce: depois de muitos passos, a taxa efetiva fica perto de zero e o treino para.

O **RMSProp**, proposto por Hinton numa aula do seu curso on-line {cite:p}`tieleman2012rmsprop`, troca a soma por uma média móvel exponencial:

$$
\mathbf{s}_t = \rho \, \mathbf{s}_{t-1} + (1-\rho) \, \mathbf{g}_t^2, \qquad \mathbf{w}_{t+1} = \mathbf{w}_t - \eta \, \frac{\mathbf{g}_t}{\sqrt{\mathbf{s}_t} + \epsilon}
$$

em que $\mathbf{g}_t = \nabla \mathcal{L}(\mathbf{w}_t)$ e as operações são feitas elemento a elemento. Com a média móvel, a taxa efetiva não vai a zero. Note que o passo $\mathbf{g}_t / \sqrt{\mathbf{s}_t}$ tem tamanho perto de 1 em cada direção, seja o gradiente grande ou pequeno. Na ravina, as duas direções andam com passos do mesmo tamanho.

```{embed} #otm-rmsprop
```

(adam)=
## Adam

O **Adam** {cite:p}`kingma2015adam` junta as duas ideias: ele usa uma média móvel dos gradientes, como o Momentum, e a divide pela raiz da média móvel dos gradientes ao quadrado, como o RMSProp. As duas médias são estimativas do primeiro e do segundo momento do gradiente, daí o nome (*adaptive moment estimation*):

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1 \, \mathbf{m}_{t-1} + (1-\beta_1) \, \mathbf{g}_t, &
\mathbf{v}_t &= \beta_2 \, \mathbf{v}_{t-1} + (1-\beta_2) \, \mathbf{g}_t^2, \\
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1-\beta_1^t}, &
\hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1-\beta_2^t}, \\
\mathbf{w}_{t+1} &= \mathbf{w}_t - \eta \, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}
$$

Os valores padrão são $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$ e $\epsilon = 10^{-8}$. As duas médias começam em zero e, por isso, ficam pequenas demais nos primeiros passos. A **correção do viés** (a divisão por $1-\beta^t$) compensa esse efeito. Ela só importa no começo do treino: depois de alguns milhares de passos, $\beta^t$ fica perto de zero.

```{embed} #otm-adam
```

O Adam é pouco sensível à escala dos gradientes e funciona bem com os mesmos hiperparâmetros em muitos problemas. Em geral, $\eta = 10^{-3}$ é um bom ponto de partida. Por isso, ele se tornou o otimizador padrão para muitas aplicações. No PyTorch, ele é `torch.optim.Adam(modelo.parameters(), lr=1e-3)`.

Como o passo do Adam tem tamanho perto de $\eta$ em cada direção, a taxa de aprendizado do Adam e a do SGD não são comparáveis. No Rosenbrock da figura acima, o SGD precisa de $\eta = 0{,}01$ e o Adam funciona bem com $\eta = 0{,}05$. Na versão on-line do widget, escolha o Rosenbrock e compare os otimizadores com a mesma taxa.

(adamw)=
## AdamW

A seção [](#l1-l2) do capítulo de Regularização mostrou que, com o SGD, a penalidade L2 na perda e o *weight decay* são a mesma coisa: os dois multiplicam os pesos por $(1 - \eta\lambda)$ a cada passo. Com o Adam, isso não é verdade. A penalidade L2 soma $\lambda \mathbf{w}$ ao gradiente, e esse termo também é dividido por $\sqrt{\hat{\mathbf{v}}_t}$. O resultado é um decaimento que depende da escala dos gradientes: os pesos com gradientes grandes quase não encolhem, e os pesos com gradientes pequenos encolhem muito mais do que $\lambda$ indica.

O **AdamW** {cite:p}`loshchilov2019adamw` separa as duas coisas. O passo do Adam usa só o gradiente da perda, e o *weight decay* é aplicado direto nos pesos (*decoupled weight decay*):

$$
\mathbf{w}_{t+1} = (1 - \eta\lambda) \, \mathbf{w}_t - \eta \, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
$$

```{embed} #otm-adamw
```

O experimento abaixo mostra a diferença. Dois pesos começam em 1. O primeiro recebe um gradiente de dados com muito ruído, e o segundo não recebe gradiente de dados. Com o AdamW, os dois encolhem perto do valor esperado de um *weight decay*. Com o Adam e a penalidade L2, o primeiro quase não encolhe, e o segundo vai quase a zero:

```{embed} #otm-adamw-demo
```

O AdamW é hoje o otimizador padrão para treinar Transformers e modelos de linguagem. No PyTorch, ele é `torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=0.01)`. Valores comuns de $\lambda$ vão de $0{,}01$ a $0{,}1$. Os vieses e os parâmetros das camadas de normalização muitas vezes ficam sem *weight decay*.

(muon)=
## Muon

Todos os otimizadores anteriores tratam cada peso como um número independente. Mas os pesos de uma camada linear formam uma matriz $W$, que transforma um vetor de entrada num vetor de saída. O **Muon** (*MomentUm Orthogonalized by Newton–Schulz*) {cite:p}`jordan2024muon` usa essa estrutura.

A observação de partida é que a atualização de uma matriz de pesos, com SGD ou Adam, tem **posto efetivo baixo**: poucas direções dominam. Se escrevemos a atualização com a decomposição em valores singulares, $G = U S V^\top$, alguns valores singulares em $S$ são muito maiores do que os outros. As direções com valores singulares pequenos quase não mudam, mesmo que sejam importantes para aprender. O Muon troca $G$ pela matriz ortogonal mais próxima:

$$
O = U V^\top
$$

A matriz $O$ tem as mesmas direções singulares de $G$, mas todos os valores singulares iguais a 1. Assim, todas as direções da atualização recebem o mesmo peso. Há uma justificativa teórica: $O$ é a direção de descida mais íngreme quando o tamanho do passo é medido pela norma espectral, que mede o quanto a camada pode mudar a sua saída {cite:p}`bernstein2024oldoptimizer`.

### A iteração de Newton–Schulz

Calcular a SVD de cada matriz em cada passo seria caro. O Muon aproxima $U V^\top$ com a **iteração de Newton–Schulz**, que usa só multiplicações de matrizes, uma operação muito rápida na GPU. Primeiro, $G$ é dividida pela sua norma de Frobenius, para que todos os valores singulares fiquem entre 0 e 1. Depois, a iteração aplica várias vezes

$$
X \leftarrow a X + b \, (X X^\top) X + c \, (X X^\top)^2 X
$$

Cada iteração aplica o polinômio $p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ a cada valor singular $\sigma$, sem mudar as direções $U$ e $V$. Os coeficientes do Muon, $(a, b, c) = (3{,}4445;\ -4{,}7750;\ 2{,}0315)$, foram escolhidos para que os valores singulares pequenos cresçam o mais depressa possível. Com 5 iterações, eles ficam entre cerca de 0,7 e 1,2: não exatamente em 1, mas perto o bastante para o treino.

```{embed} #otm-newton-schulz
```

O widget abaixo mostra os valores singulares de uma matriz parecida com um gradiente durante as iterações. Na versão on-line, compare a quíntica do Muon com a cúbica clássica ($a = 1{,}5$, $b = -0{,}5$, $c = 0$), que converge para exatamente 1, mas devagar.

:::{anywidget} ./widgets/otimizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "newton-schulz", "titulo": "Valores singulares durante a iteração de Newton–Schulz"}
:::

:::{figure} figures/otimizacao/newton_schulz.png
:class: hidden
:width: 100%
Valores singulares de uma matriz $64 \times 128$, parecida com um gradiente, durante a iteração de Newton–Schulz. A quíntica do Muon (esquerda) leva os valores singulares para perto de 1 em 5 iterações (faixa cinza). A cúbica clássica (direita) converge para 1, mas os valores pequenos crescem devagar.
:::

### O algoritmo

O Muon junta o momentum e a ortogonalização. Para cada matriz de pesos $W$:

$$
\begin{aligned}
B_t &= \mu \, B_{t-1} + G_t \\
O_t &= \text{NewtonSchulz}(G_t + \mu B_t) \\
W_{t+1} &= (1 - \eta\lambda) \, W_t - \eta \, s \, O_t
\end{aligned}
$$

O momentum usa $\mu = 0{,}95$ com a forma de Nesterov ($G_t + \mu B_t$), e o *weight decay* é separado, como no AdamW. O fator $s$ ajusta o passo à forma da matriz. No Muon original, $s = \sqrt{\max(1, \text{linhas}/\text{colunas})}$, e a taxa de aprendizado típica é $\eta = 0{,}02$. Uma variante ajusta $s$ para que a atualização tenha a mesma escala da do AdamW; assim, o Muon pode usar a mesma taxa de aprendizado e o mesmo *weight decay* do AdamW {cite:p}`liu2025muon`.

```{embed} #otm-muon
```

### Onde usar o Muon

O Muon só faz sentido para matrizes das camadas ocultas: camadas lineares e convolucionais (um filtro convolucional de forma $C_\text{saída} \times C_\text{entrada} \times k \times k$ é tratado como uma matriz $C_\text{saída} \times C_\text{entrada} k^2$). Os vieses e os parâmetros das camadas de normalização são vetores. A camada de *embedding* e a última camada têm outro papel: cada linha do *embedding* é um vetor de uma palavra, e a última camada produz os *logits*. Esses parâmetros ficam com o AdamW. Por isso, na prática, o treino usa dois otimizadores:

```{embed} #otm-muon-grupos
```

Desde a versão 2.9, o PyTorch tem o `torch.optim.Muon`. Ele aceita só parâmetros com 2 dimensões, e o argumento `adjust_lr_fn="match_rms_adamw"` ativa a escala compatível com o AdamW.

O Muon ficou conhecido em 2024, quando bateu os recordes de tempo para treinar uma CNN no CIFAR-10 e um modelo de linguagem do tipo GPT-2 {cite:p}`jordan2024muon`. Em 2025, {cite:t}`liu2025muon` treinaram modelos de linguagem grandes com o Muon e precisaram de cerca de metade da computação do AdamW para chegar à mesma perda. A ortogonalização custa algumas multiplicações de matrizes a mais por passo, um aumento pequeno no tempo de cada passo.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/02_muon.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/02_muon.ipynb)

O notebook implementa a iteração de Newton–Schulz e o Muon, compara a implementação com o `torch.optim.Muon` e mostra como dividir os parâmetros entre o Muon e o AdamW. Ele não precisa de GPU.
:::

(otm-comparacao)=
## Os otimizadores na prática

Para comparar os otimizadores numa rede real, treinamos uma CNN com BatchNorm, no estilo VGG, com cerca de 1,6 milhão de parâmetros, no CIFAR-10 completo (50 mil imagens de treino), com *data augmentation*:

```{embed} #otm-cnn
```

Cada otimizador tem uma taxa padrão, um valor comum na literatura. Primeiro, testamos cinco taxas para cada otimizador: a padrão multiplicada por 0,1, 0,3, 1, 3 e 10. Depois, treinamos cada otimizador com a melhor taxa, por 30 épocas e com 3 sementes. Todos usam o mesmo *schedule*, com *warmup* e decaimento cosseno. No Muon, as convoluções usam o Muon, e os parâmetros da BatchNorm e a camada de saída usam o AdamW:

```{embed} #otm-criar-otimizador
```

### Busca da taxa de aprendizado

O gráfico abaixo mostra o fim de cada treino curto da busca (15 épocas, 1 semente). O eixo horizontal é a taxa usada dividida pela taxa padrão do otimizador. Na versão on-line, troque entre perda e acurácia.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/otimizacao/otimizadores_taxa.json", "metrica": "acc", "titulo": "Busca da taxa de aprendizado (CIFAR-10, 15 épocas)"}
:::

:::{figure} figures/otimizacao/otimizadores_taxa_curvas.png
:class: hidden
:width: 100%
Perda (esquerda) e acurácia (direita) de validação no fim de treinos de 15 épocas, para cinco taxas de aprendizado por otimizador. O eixo horizontal é a taxa dividida pela taxa padrão: 0,1 no SGD, $10^{-3}$ no Adam e no AdamW e 0,02 no Muon.
:::

A busca mostra três pontos:

- **A taxa padrão não é a melhor.** Para os quatro otimizadores, a melhor taxa ficou 3 a 10 vezes acima da padrão: 0,3 no SGD, $3 \cdot 10^{-3}$ no Adam, $10^{-2}$ no AdamW e 0,06 no Muon. Com um treino curto, com *warmup* e decaimento cosseno, taxas maiores são seguras. Sempre vale fazer a busca.
- **O SGD diverge de repente.** Com 10 vezes a taxa padrão ($\eta = 1$), a acurácia de validação do SGD cai de 90% para 71%. O Adam e o AdamW quase não mudam com a mesma multiplicação, porque o tamanho do passo deles não depende da escala do gradiente.
- **O Muon é o menos sensível à taxa.** Com um décimo da taxa padrão, o Muon ainda chega a 88% de validação, enquanto o Adam e o AdamW ficam em 80%. Com todas as cinco taxas testadas, o Muon teve a maior acurácia de validação.

No AdamW, a melhor taxa foi a maior que testamos. Uma taxa ainda maior poderia ser um pouco melhor, então o resultado do AdamW abaixo pode estar um pouco subestimado.

### Comparação com a melhor taxa

As curvas abaixo mostram o treino de 30 épocas com a melhor taxa de cada otimizador, com a média de 3 sementes.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/otimizacao/otimizadores.json", "metrica": "acc", "titulo": "Quatro otimizadores no CIFAR-10 completo"}
:::

:::{figure} figures/otimizacao/otimizadores_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN com SGD com momentum, Adam, AdamW e Muon + AdamW, cada um com a melhor taxa da busca. Média de 3 sementes.
:::

| Otimizador | Taxa | Treino | Validação | Perda de val. | Segundos por época (T4) |
|---|---|---|---|---|---|
| SGD + momentum | 0,3 | 99,1% | 91,8% ± 0,1 | 0,248 | 18,9 |
| Adam | $3 \cdot 10^{-3}$ | 99,8% | 91,5% ± 0,2 | 0,273 | 19,1 |
| AdamW | $10^{-2}$ | 99,7% | 91,8% ± 0,2 | 0,254 | 19,0 |
| Muon + AdamW | 0,06 | 99,6% | **92,8% ± 0,2** | **0,221** | 20,1 |

Os resultados (média e desvio padrão de 3 sementes, no fim do treino) mostram:

- **O Muon teve o melhor resultado**: 92,8% de acurácia de validação, 1 ponto acima dos outros, e a menor perda de validação. A diferença é cerca de 5 vezes maior do que o desvio padrão entre as sementes.
- **O Muon também aprende mais depressa.** Depois de 3 épocas, ele já chega a 82% de validação, contra 78% do Adam, 73% do AdamW e 64% do SGD.
- **O SGD, o Adam e o AdamW terminam quase empatados** (91,5% a 91,8%). O SGD começa mais devagar e com mais oscilação, porque a sua taxa é alta, mas alcança os outros no fim, quando o decaimento cosseno reduz a taxa.
- **O custo do Muon é pequeno**: cerca de 6% a mais de tempo por época, por causa das iterações de Newton–Schulz.

Com *data augmentation* e decaimento cosseno, nenhum otimizador sofre de overfitting forte neste experimento: a perda de validação diminui até a última época. Mesmo assim, a acurácia de treino chega perto de 100%, e a diferença entre treino e validação continua entre 7 e 8 pontos.

Um aviso: este é um só problema, com uma só rede. Comparações justas entre otimizadores são difíceis, porque cada um precisa da sua própria busca de hiperparâmetros, e os resultados mudam com o modelo e os dados. Em outros problemas, a ordem pode ser outra. Aqui, só a taxa de aprendizado foi ajustada.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/03_otimizadores_cifar.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/03_otimizadores_cifar.ipynb)

O notebook faz a busca da taxa de aprendizado, treina os quatro otimizadores com 3 sementes e mede o tempo de cada época. Numa GPU T4 do Colab, ele levou cerca de 4 horas.
:::

## Outros otimizadores

Há muitas outras variações. Três delas aparecem com frequência:

- O **Nadam** {cite:p}`dozat2016nadam` usa o momentum de Nesterov dentro do Adam.
- O **AMSGrad** {cite:p}`reddi2018amsgrad` usa o maior valor de $\hat{\mathbf{v}}_t$ visto até agora, em vez da média móvel. Ele corrige um caso em que o Adam não converge, mas raramente melhora o resultado na prática.
- O **AdaGrad** {cite:p}`duchi2011adagrad`, visto acima, ainda é útil em problemas com características esparsas.

## Qual otimizador usar

| Situação | Otimizador | Ponto de partida |
|---|---|---|
| Primeiro treino de um modelo novo | AdamW | $\eta = 10^{-3}$, $\lambda = 0{,}01$ a $0{,}1$ |
| Transformers e modelos de linguagem | AdamW ou Muon + AdamW | AdamW: $\eta = 3 \cdot 10^{-4}$ a $10^{-3}$, $\lambda = 0{,}1$; Muon: $\eta = 0{,}02$ |
| CNNs para visão, quando há tempo para ajustar | SGD com momentum (Nesterov) | $\eta = 0{,}1$, $\beta = 0{,}9$, L2 de $5 \cdot 10^{-4}$ |
| Ajuste fino (*fine-tuning*) de um modelo pré-treinado | AdamW | $\eta$ 10 a 100 vezes menor do que no pré-treino |

Em todos os casos, a taxa de aprendizado é o hiperparâmetro mais importante. Ela deve ser escolhida com uma busca em escala logarítmica e usada com um *schedule*, como mostra o próximo capítulo.

## Exercícios

1. No widget da ravina, encontre a maior taxa de aprendizado com que o SGD ainda converge. Compare com o valor teórico $\eta < 2 / L$, em que $L = 2$ é a maior curvatura da função.
2. No notebook 01, mude o $\lambda$ do exemplo do AdamW. Para quais valores o Adam com L2 e o AdamW dão resultados parecidos?
3. No notebook 02, aplique a iteração de Newton–Schulz com 1, 3, 5 e 10 passos a uma matriz de gradiente e meça o tempo de cada um. Compare com o tempo de `torch.linalg.svd`.
