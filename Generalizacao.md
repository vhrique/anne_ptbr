# Generalização e Overfitting

Uma rede neural moderna tem muitos parâmetros, muitas vezes mais do que o número de exemplos de treino. Com essa capacidade, a rede pode memorizar o conjunto de treino em vez de aprender padrões que se aplicam a dados novos. Este capítulo mostra como medir esse problema e três comportamentos que complicam a relação entre o erro de treino e o erro em dados novos: *shortcut learning*, *double descent* e *grokking*. Os próximos capítulos apresentam técnicas que estabilizam o treino e que reduzem o problema.

(overfitting)=
## Overfitting e generalização

O objetivo do treino é **generalizar**: ter um erro baixo em exemplos que a rede não viu. Durante o treino, só podemos medir o erro no conjunto de treino. Por isso, separamos um **conjunto de validação**, que não é usado para atualizar os pesos, e medimos o erro nele ao longo do treino.

No início do treino, o erro de treino e o erro de validação diminuem juntos. Depois de algumas épocas, a rede começa a ajustar detalhes que só existem nos exemplos de treino, como ruído e particularidades de cada imagem. O erro de treino continua a diminuir, mas o erro de validação para de diminuir e depois aumenta. Esse comportamento é o **overfitting** (sobreajuste). A diferença entre o desempenho de treino e o de validação é a **lacuna de generalização**.

Redes profundas conseguem memorizar conjuntos de treino inteiros, mesmo quando os rótulos são aleatórios {cite:p}`zhang2017rethinking`. Assim, o número de parâmetros sozinho não explica quando uma rede generaliza bem. Na prática, controlamos o overfitting com as técnicas dos capítulos [](./Regularizacao.md) e [](./Regularizacao_Dados.md) e acompanhamos sempre as curvas de treino e de validação.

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

Uma solução simples é parar o treino na época com a menor perda de validação (*early stopping*). As técnicas de regularização atacam a causa do problema: elas reduzem a lacuna de generalização em vez de só interromper o treino.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/01_baseline.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/01_baseline.ipynb)

O notebook carrega os dados, treina a rede com 3 sementes e gera as curvas acima. Os notebooks dos capítulos de Normalização e de Regularização usam a mesma linha de base.
:::

:::{note} Generalização tardia
A regra "pare quando a validação piorar" funciona na maioria dos casos, mas há exceções. No fenômeno chamado *grokking*, uma rede treinada em tarefas algorítmicas pequenas, como a soma modular, chega a 100% de acurácia de treino e fica muitas épocas sem generalizar. Depois de milhares de passos a mais, a acurácia de validação sobe de repente para perto de 100% {cite:p}`power2022grokking`. Nesses experimentos, o *weight decay*, uma penalidade que encolhe os pesos (veja [](#l1-l2)), foi o fator que mais acelerou a generalização. Um efeito parecido aparece no *double descent*: quando aumentamos o tamanho do modelo ou o número de épocas, o erro de teste pode piorar e depois melhorar outra vez {cite:p}`nakkiran2019double`. Esses resultados mostram que a relação entre overfitting e generalização em redes profundas ainda não é totalmente entendida. A seção [](#grokking) mostra um experimento de grokking.
:::

(shortcut-learning)=
## Shortcut learning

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

(grokking)=
## Grokking e weight decay

No quadro "Generalização tardia", no início do capítulo, vimos que uma rede pode generalizar muito depois de decorar o treino. Para ver isso acontecer, usamos a tarefa do artigo original {cite:p}`power2022grokking`: a soma módulo 97. A rede recebe dois números $a$ e $b$ e deve prever $(a + b) \bmod 97$. Usamos 30% dos 9.409 pares possíveis para treino e o resto para validação. A rede só acerta a validação se aprender a regra da soma, porque ela nunca vê esses pares no treino.

```{embed} #reg-grok-dados
```

O modelo é um Transformer de uma camada, treinado com AdamW e o lote completo, por 30 mil passos. Comparamos três valores de weight decay, a penalidade que multiplica os pesos por um fator um pouco menor que 1 a cada passo (veja [](#l1-l2)). O eixo horizontal está em escala logarítmica.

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

Uma explicação comum é a seguinte. Há muitas formas de acertar o treino. Decorar os pares exige pesos grandes, e uma solução que usa a estrutura da soma modular exige pesos menores. O weight decay puxa a rede, aos poucos, da primeira solução para a segunda. Esse experimento mostra também por que a parada antecipada (*early stopping*) pode enganar: aqui, ela pararia o treino perto do passo 200, muito antes da generalização.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/05_grokking.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/regularizacao/05_grokking.ipynb)

O notebook treina o Transformer na soma modular com três valores de weight decay e gera as curvas acima. Em uma GPU, ele leva cerca de 1 hora; para um teste rápido, use menos passos ou uma semente só.
:::
