# Destilação e Auto-destilação

Nos capítulos anteriores, o sinal de treino veio dos rótulos ou dos próprios dados. Neste capítulo, ele vem da **saída de outra rede**. A rede que dá o sinal é o **professor**, e a rede que aprende é o **aluno**.

A destilação surgiu para comprimir modelos: um modelo pequeno imita um modelo grande, ou um *ensemble* de modelos {cite:p}`bucila2006compression,hinton2015distilling`. Hoje, o seu uso é mais amplo. Podemos separar os métodos por duas perguntas: de onde vem o professor, e se o treino usa rótulos.

| | Com rótulos | Sem rótulos |
|---|---|---|
| **O professor é outro modelo** | [Destilação clássica](#destilacao-classica) | [Destilação com dados sem rótulo](#dados-sem-rotulo) |
| **O professor vem do próprio modelo** | [Auto-destilação](#auto-destilacao-rotulos): Born-Again Networks, Mean Teacher | BYOL e DINO |

Os métodos do último quadro, como o BYOL, são também [aprendizagem auto-supervisionada](./05b_Aprendizagem_Auto_Supervisionado.ipynb), porque nenhum rótulo entra no treino. A destilação em geral é mais ampla: ela funciona com e sem rótulos, entre modelos diferentes e com poucos ou muitos dados.

(destilacao-classica)=
## Destilação clássica

### Soft labels e temperatura

Um rótulo *one-hot* diz só qual é a classe certa. A saída de uma rede treinada diz mais: para uma imagem de gato, ela pode dar uma probabilidade pequena a "cachorro" e uma probabilidade quase zero a "caminhão". Essas diferenças mostram quais classes o professor considera parecidas. {cite:t}`hinton2015distilling` usam as probabilidades do professor como alvo do aluno. Esses alvos têm o nome de ***soft labels***.

Há um problema prático: uma rede bem treinada costuma dar quase toda a probabilidade a uma classe, e as diferenças entre as outras quase desaparecem. A solução é dividir os logits $z_k$ por uma **temperatura** $T$ antes da softmax:

$$
p_k(T) = \frac{\exp(z_k / T)}{\sum_j \exp(z_j / T)}
$$

Com $T = 1$, temos a softmax comum. Com $T > 1$, a distribuição fica mais suave, e as classes com probabilidade pequena passam a ter peso no treino. A figura abaixo usa as saídas reais do professor do nosso experimento. Na versão on-line, você pode trocar a imagem e a temperatura.

:::{anywidget} ./widgets/destilacao.mjs
:css: ./widgets/estilo.css
{"tipo": "temperatura", "dados": "data/resultados/destilacao/soft_labels.json", "T": 4, "titulo": "Saída do professor com temperatura (CIFAR-10)"}
:::

:::{figure} figures/destilacao/soft_labels.png
:class: hidden
:width: 100%
Saída do professor para uma imagem de validação, com três temperaturas. Nesta imagem de gato, a segunda classe do professor é "sapo".
:::

### A perda de destilação

O aluno usa a mesma temperatura e minimiza a divergência KL entre a distribuição do professor e a sua. Quando há rótulos, somamos a entropia cruzada comum:

$$
\mathcal{L} = \alpha \, T^2 \, \text{KL}\big(\mathbf{p}^{\text{prof}}(T) \,\|\, \mathbf{p}^{\text{aluno}}(T)\big) + (1 - \alpha) \, \text{CE}\big(\mathbf{y}, \mathbf{p}^{\text{aluno}}(1)\big)
$$

Os gradientes do primeiro termo diminuem na proporção de $1/T^2$. O fator $T^2$ compensa essa redução, e assim o equilíbrio entre os dois termos muda pouco quando mudamos a temperatura {cite:p}`hinton2015distilling`. O professor fica congelado: o gradiente só passa pelo aluno.

```{embed} #dest-perda
```

### Destilação na prática

O professor é uma ResNet com 2,8 milhões de parâmetros. O aluno é uma CNN com 24 mil parâmetros, 114 vezes menor. O professor e o aluno recebem a mesma versão aumentada de cada imagem. {cite:t}`beyer2022patient` mostraram que essa consistência é importante, e também que a destilação melhora com treinos longos.

Treinamos o aluno só com os rótulos e com destilação ($\alpha = 0{,}9$) em três temperaturas, com 5 mil e com 50 mil imagens do CIFAR-10. As curvas mostram o treino com 50 mil imagens.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/destilacao/destilacao_50k.json", "metrica": "acc", "series": ["Só rótulos", "Destilação, T = 1", "Destilação, T = 4", "T = 4, professor com LS"], "titulo": "Aluno com e sem professor (50 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/destilacao/destilacao_50k_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) do aluno, com 50 mil imagens. Média de 3 sementes.
:::

| Aluno | Validação, 5 mil imagens | Validação, 50 mil imagens | Perda de val., 50 mil |
|---|---|---|---|
| Só rótulos | 68,6% ± 0,5% | 76,9% ± 0,1% | 0,667 |
| Destilação, $T = 1$ | 68,8% ± 0,4% | 77,0% ± 0,3% | 0,663 |
| Destilação, $T = 4$ | 71,9% ± 0,6% | 79,9% ± 0,3% | 0,724 |
| Destilação, $T = 10$ | 71,7% ± 0,1% | 79,1% ± 0,1% | 0,762 |
| $T = 4$, professor com label smoothing | 67,7% ± 0,2% | 75,1% ± 0,2% | 0,841 |
| *Professor* | 80,3% ± 0,3% | 93,9% ± 0,0% | – |

Com $T = 4$, o aluno ganha cerca de 3 pontos nos dois casos. A destilação não serve só para poucos dados: o ganho com 50 mil imagens é quase igual ao ganho com 5 mil.

A temperatura é decisiva. Com $T = 1$, o aluno fica igual ao aluno sem professor. Isso é coerente com o problema da seção anterior: a saída do professor nas imagens de treino é quase um rótulo *one-hot*, e o aluno recebe pouca informação nova. Entre $T = 4$ e $T = 10$, a diferença é pequena.

A tabela mostra também um custo: com $T = 4$ e $T = 10$, a acurácia sobe, mas a perda de validação **piora**. Uma causa provável é que o aluno aprende com os logits divididos por $T$, e a perda de validação usa $T = 1$. As probabilidades do aluno podem ficar, assim, menos [calibradas](#l1-l2). Se a aplicação usa as probabilidades, e não só a classe, é preciso verificar esse ponto.

Por fim, o aluno com 50 mil imagens continua longe do professor: 79,9% contra 93,9%. A destilação melhora o aluno, mas não elimina a diferença de capacidade entre as duas redes.

### Label smoothing no professor

O [label smoothing](#label-smoothing) também usa alvos suaves, mas a sua suavização é igual para todas as classes erradas. Ele não informa quais classes são parecidas. Um professor treinado com label smoothing perde parte dessa informação: {cite:t}`muller2019labelsmoothing` mostraram que ele pode ter acurácia maior e, mesmo assim, ensinar pior. O nosso experimento mostra o mesmo efeito. O professor com label smoothing é melhor que o professor comum (94,4% contra 93,9% com 50 mil imagens), mas o seu aluno fica quase 5 pontos abaixo do aluno do professor comum, e abaixo até do aluno que usa só os rótulos. Com $T = 4$, um alvo que já era suave fica ainda mais uniforme, o que pode aumentar esse efeito.

### O que o aluno pode imitar

A saída final é o alvo mais comum, mas não é o único:

- **Características intermediárias:** nas FitNets, uma camada interna do aluno aprende a prever uma camada interna do professor {cite:p}`romero2015fitnets`. Como as camadas têm tamanhos diferentes, uma projeção treinável liga as duas. Isso ajuda a treinar alunos mais profundos e mais finos que o professor.
- **Decisão do professor:** o alvo é só a classe que o professor escolheu (*hard distillation*). O DeiT, um Transformer de visão, tem um token extra, o *distillation token*, que aprende com essa decisão, enquanto o token de classe aprende com o rótulo {cite:p}`touvron2021deit`. No DeiT, a decisão do professor funcionou melhor que os soft labels, e uma CNN foi um professor melhor que outro Transformer.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/destilacao/01_destilacao.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/destilacao/01_destilacao.ipynb)

O notebook implementa a perda de destilação, treina os professores e os alunos com 5 mil e 50 mil imagens e gera as figuras acima.
:::

(dados-sem-rotulo)=
## Destilação com dados sem rótulo

Com $\alpha = 1$, a perda de destilação não usa os rótulos. O professor pode então ensinar em imagens que ninguém rotulou. Isso muda o papel da destilação: ela transforma dados sem rótulo, que são baratos, em dados de treino. {cite:t}`xie2020noisystudent` usaram essa ideia com 300 milhões de imagens sem rótulo. O professor gerou os rótulos, e um aluno **maior ou igual** ao professor, treinado com ruído (Dropout e data augmentation), superou o professor no ImageNet.

No nosso experimento, o professor vê só 5 mil imagens com rótulo. Os alunos têm todos o mesmo número de passos de treino. O que muda é o conjunto de imagens e o alvo:

```{embed} #dest-sem-rotulo
```

Na configuração "Pseudo-rótulos", o alvo é a classe que o professor escolheu. Na configuração "Destilação", o alvo é a distribuição do professor com $T = 4$. A última configuração usa os 50 mil rótulos verdadeiros e serve de referência.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/destilacao/dados_sem_rotulo.json", "metrica": "acc", "series": ["5 mil rótulos", "Destilação, 5 mil imagens", "Destilação, 50 mil imagens", "50 mil rótulos (referência)"], "titulo": "Destilação com imagens sem rótulo (CIFAR-10)"}
:::

:::{figure} figures/destilacao/dados_sem_rotulo_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) do aluno, com imagens com e sem rótulo. A acurácia de treino é medida nas 5 mil imagens com rótulo. Média de 3 sementes.
:::

| Aluno | Rótulos usados | Validação | Perda de val. |
|---|---|---|---|
| 5 mil rótulos | 5 mil | 70,5% ± 0,3% | 0,875 |
| Destilação, 5 mil imagens | 5 mil (só no professor) | 74,4% ± 0,2% | 1,081 |
| Pseudo-rótulos, 50 mil imagens | 5 mil (só no professor) | 74,4% ± 0,3% | 0,749 |
| Destilação, 50 mil imagens | 5 mil (só no professor) | 76,6% ± 0,2% | 0,876 |
| 50 mil rótulos (referência) | 50 mil | 77,2% ± 0,3% | 0,665 |

O professor tem 80,4% de acurácia na validação e acerta 80,8% das 45 mil imagens sem rótulo. Mesmo com esses erros, o aluno destilado nas 50 mil imagens chega a 76,6%, só 0,6 ponto abaixo do aluno que usa os 50 mil rótulos verdadeiros.

O ganho de 6 pontos tem duas partes. Com as mesmas 5 mil imagens, a troca dos rótulos pela distribuição do professor já dá cerca de 4 pontos. As 45 mil imagens novas dão mais 2. Nas mesmas 50 mil imagens, a distribuição do professor é 2 pontos melhor que os pseudo-rótulos. Uma explicação é que um pseudo-rótulo errado é um erro completo, enquanto a distribuição ainda dá alguma probabilidade a outras classes. A perda de validação, porém, é menor com os pseudo-rótulos, como no experimento anterior.

A comparação tem um limite: as imagens sem rótulo vêm da mesma distribuição que as rotuladas. Com imagens de outra origem, o professor erra mais, e o ganho pode ser menor.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/destilacao/02_dados_sem_rotulo.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/destilacao/02_dados_sem_rotulo.ipynb)

O notebook treina o professor com 5 mil rótulos e compara os cinco alunos.
:::

(auto-destilacao-rotulos)=
## Auto-destilação com rótulos

Na auto-destilação, o professor não é um modelo maior: ele vem do próprio modelo. O objetivo não é mais comprimir, e sim melhorar o treino. Há duas formas principais, que diferem no momento em que o professor é criado.

### Gerações: Born-Again Networks

{cite:t}`furlanello2018bornagain` treinam uma rede com rótulos e depois a usam como professor de uma rede nova, com a **mesma arquitetura** e outra inicialização. O processo pode ser repetido por várias gerações. Nos experimentos deles, os alunos superaram os professores no CIFAR-10 e no CIFAR-100.

À primeira vista, isso é estranho: o aluno não recebe nenhum dado novo. {cite:t}`allenzhu2023ensemble` propõem uma explicação. Redes com inicializações diferentes aprendem conjuntos diferentes de características úteis. O aluno aprende as suas e também as do professor, o que se parece com um pequeno *ensemble* dentro de uma só rede.

```{embed} #dest-geracoes
```

Repetimos a ideia com a ResNet do primeiro experimento e 5 mil imagens, com $T = 4$ e $\alpha = 0{,}9$:

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/destilacao/born_again.json", "metrica": "acc", "titulo": "Gerações com a mesma arquitetura (5 mil imagens do CIFAR-10)"}
:::

:::{figure} figures/destilacao/born_again_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) de quatro gerações da mesma ResNet. Média de 3 sementes.
:::

| Configuração | Treino | Validação | Perda de val. |
|---|---|---|---|
| Geração 0 (só rótulos) | 100,0% | 80,6% ± 0,5% | 0,816 |
| Geração 1 | 100,0% | 81,3% ± 0,3% | 0,805 |
| Geração 2 | 100,0% | 81,7% ± 0,1% | 0,814 |
| Geração 3 | 100,0% | 81,6% ± 0,2% | 0,819 |
| *Ensemble* das 4 gerações | – | 82,2% ± 0,3% | – |
| *Ensemble* de 3 redes da geração 0 | – | 82,1% | – |

O ganho existe, mas é pequeno: cerca de 1 ponto da geração 0 até a geração 2. Nas três sementes, a geração 1 foi melhor que a geração 0. A geração 3 não melhora mais, e a perda de validação quase não muda. Com só 3 sementes, diferenças de poucos décimos não são conclusivas.

Os dois *ensembles* chegam a cerca de 82%, meio ponto acima da melhor geração. Uma rede da geração 2 recupera, então, boa parte do ganho de um *ensemble*, com o custo de uma só rede na inferência. Isso é compatível com a explicação de {cite:t}`allenzhu2023ensemble`, mas não a prova. O custo aparece no treino: para chegar à geração 2, treinamos três redes.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/destilacao/03_born_again.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/destilacao/03_born_again.ipynb)

O notebook treina quatro gerações da mesma rede e as compara com dois *ensembles*.
:::

### Professor por média móvel: Mean Teacher

As gerações precisam de um treino completo para cada professor. O **Mean Teacher** {cite:p}`tarvainen2017meanteacher` cria o professor **durante** o treino do aluno: os pesos do professor $\bar{\mathbf{w}}$ são a média móvel exponencial (EMA) dos pesos do aluno $\mathbf{w}$, como na seção [Weight Averaging](#weight-averaging):

$$
\bar{\mathbf{w}} \leftarrow \beta \, \bar{\mathbf{w}} + (1 - \beta) \, \mathbf{w}
$$

Vimos que a EMA costuma ser melhor que os pesos atuais. Aqui, essa vantagem volta para o treino: o aluno aprende a imitar uma versão um pouco melhor e mais estável de si mesmo. O gradiente não passa pelo professor, que só muda pela média.

:::{anywidget} ./widgets/destilacao.mjs
:css: ./widgets/estilo.css
{"tipo": "ema", "beta": 0.98, "titulo": "Um peso do aluno e o mesmo peso do professor"}
:::

:::{figure} figures/destilacao/ema_professor.png
:class: hidden
:width: 90%
Um peso do aluno (simulado) e o mesmo peso do professor, para três valores de $\beta$. Um $\beta$ maior dá um professor mais estável, mas mais atrasado.
:::

O Mean Teacher foi criado para aprendizagem **semi-supervisionada**, com poucos rótulos e muitos dados sem rótulo. A perda tem dois termos: a entropia cruzada, só nos exemplos com rótulo, e um termo de **consistência**, em todos os exemplos. O termo de consistência pede que o aluno e o professor deem a mesma saída para duas versões diferentes da mesma entrada, por exemplo, com ruído ou com data augmentation. Com 4 mil rótulos do CIFAR-10, o método reduziu o melhor erro publicado até então de 10,55% para 6,28% {cite:p}`tarvainen2017meanteacher`.

Os rótulos têm aqui um papel que é fácil de não ver. Sem eles, o termo de consistência tem uma solução inútil: o aluno e o professor dão a mesma saída constante para todas as entradas. Esse é o problema do **colapso**. Métodos como BYOL e DINO usam um professor por EMA sem nenhum rótulo, e por isso precisam de outros mecanismos para evitá-lo.
