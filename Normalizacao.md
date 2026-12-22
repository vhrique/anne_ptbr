(normalizacao)=
# Camadas de Normalização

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

## Local Response Normalization

A Local Response Normalization (LRN) é uma técnica de normalização usada em redes neurais convolucionais, introduzida pela primeira vez na AlexNet {cite:p}`krizhevsky2012imagenet`. Inspirada pela inibição lateral em neurônios biológicos, a LRN normaliza a ativação de um neurônio considerando a resposta de seus neurônios vizinhos dentro de uma pequena região. Isso ajuda a destacar ativações mais fortes e suprimir as mais fracas, promovendo uma competição entre neurônios e melhorando a generalização da rede. Embora tenha sido popular em arquiteturas antigas, como AlexNet e GoogLeNet, o LRN foi substituído por métodos mais modernos, como o Batch Normalization.

:::{figure} figures/regularizacao/norm_lrnorm.png
:width: 55%
Local Response Normalization: para uma amostra e uma posição, a ativação de um canal é normalizada pelos canais vizinhos.
:::

## Batch Normalization

Batch Normalization (BN), introduzido por Ioffe e Szegedy em 2015 {cite:p}`ioffe2015batch`, é uma técnica que normaliza as ativações de uma camada neural para cada mini-lote durante o treinamento. O principal objetivo do Batch Normalization é mitigar o problema do deslocamento interno da covariância, que ocorre quando as distribuições das ativações mudam de forma significativa entre as camadas durante o treinamento, dificultando a convergência. Ao normalizar as ativações de cada mini-lote com base na média e na variância, o BN estabiliza e acelera o treinamento, permitindo o uso de taxas de aprendizado maiores. Além disso, o BN atua como uma forma de regularização, reduzindo a necessidade de técnicas como o Dropout, e facilita o treinamento de redes neurais mais profundas. Essa técnica foi amplamente adotada em arquiteturas modernas, como a ResNet, e se tornou um componente padrão na maioria das redes neurais convolucionais.

:::{figure} figures/regularizacao/norm_batchnorm.png
:width: 55%
Batch Normalization: para cada canal, a média e a variância são calculadas com todas as amostras do lote e todas as posições.
:::

## Layer Normalization

Por outro lado, a Layer Normalization (LayerNorm) normaliza cada amostra de forma independente, sem depender de outras amostras no lote, preservando assim as dependências temporais e contextuais dentro das sequências.
A LayerNorm foi introduzida em 2016, por Jimmy Lei Ba, Jamie Ryan Kiros e Geoffrey Hinton {cite:p}`ba2016layer`. A técnica foi desenvolvida para normalizar as ativações das camadas de redes neurais recorrentes de forma independente em cada amostra, ao invés de calcular as estatísticas em lotes de dados como no Batch Normalization.

:::{figure} figures/regularizacao/norm_layernorm.png
:width: 55%
Layer Normalization: para cada amostra, a média e a variância são calculadas com todos os canais e posições.
:::

## Outras camadas de Normalização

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

## Normalização na prática

Para ver o efeito da normalização, usamos uma CNN pequena, treinada com só 5 mil imagens do CIFAR-10 {cite:p}`krizhevsky2009cifar`. Ela é a rede do experimento de referência, descrito em detalhe em [](#overfitting). Com tão poucos dados, a rede decora o conjunto de treino e o desempenho em dados novos para de melhorar: é o *overfitting*, tema do próximo capítulo. Colocamos uma camada de normalização depois de cada convolução. Em uma camada convolucional, a LayerNorm é uma GroupNorm com um só grupo:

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
