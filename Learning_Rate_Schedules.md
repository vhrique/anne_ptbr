# Learning Rate Schedules

A taxa de aprendizado $\eta$ é o hiperparâmetro mais importante do treino. O capítulo [](./Otimizacao.md) usou uma taxa fixa para explicar cada otimizador, mas, na prática, a taxa muda ao longo do treino. A regra que define $\eta_t$ em cada passo $t$ é o ***learning rate schedule***.

A razão para mudar a taxa é simples. No começo do treino, os pesos estão longe de uma boa solução, e passos grandes ajudam a chegar perto dela depressa. Perto do fim, passos grandes atrapalham: com o ruído do mini-batch, os pesos ficam pulando em volta do mínimo, e a perda para de cair. Uma taxa que diminui ao longo do treino junta as duas fases.

(lrs-escolha)=
## Escolha da taxa de aprendizado

Antes de escolher um *schedule*, é preciso escolher a taxa máxima $\eta_\text{max}$. Se ela é grande demais, a perda oscila ou diverge. Se é pequena demais, o treino é lento e pode parar numa região ruim. O melhor valor depende do modelo, do otimizador e do tamanho do lote, e por isso a busca é sempre empírica:

- Teste valores em **escala logarítmica**, por exemplo $10^{-4}$, $3 \cdot 10^{-4}$, $10^{-3}$, $3 \cdot 10^{-3}$, com poucos treinos curtos, e escolha pelo conjunto de validação. O [experimento do capítulo de Otimização](#otm-comparacao) faz essa busca para quatro otimizadores.
- No ***LR range test*** {cite:p}`smith2017cyclical`, a taxa cresce de forma exponencial durante um só treino curto, de um valor muito pequeno até um valor que faz a perda divergir. A taxa máxima boa fica um pouco abaixo do ponto em que a perda para de cair.
- Quando o tamanho do lote aumenta $k$ vezes, a taxa do SGD pode aumentar cerca de $k$ vezes, até um limite {cite:p}`goyal2017accurate`.

(lrs-formas)=
## Formas comuns

Os *schedules* mais usados são:

- **Constante**: a mesma taxa do começo ao fim. É simples, mas a perda final é pior.
- **Step decay**: a taxa é dividida por 10 em pontos fixos do treino. As ResNets foram treinadas assim, com a taxa dividida por 10 quando a perda de validação parava de melhorar {cite:p}`he2016deep`.
- **Decaimento cosseno**: a taxa desce como meio ciclo de um cosseno, de $\eta_\text{max}$ até perto de zero {cite:p}`loshchilov2017sgdr`:

$$
\eta_t = \eta_\text{min} + \frac{1}{2} (\eta_\text{max} - \eta_\text{min}) \left(1 + \cos \frac{\pi t}{T}\right)
$$

  em que $T$ é o número total de passos. O decaimento é lento no começo e no fim e rápido no meio. Ele não tem hiperparâmetros além de $T$, e por isso é o *schedule* mais usado hoje. A proposta original também reinicia a taxa em $\eta_\text{max}$ várias vezes durante o treino (*warm restarts*).
- **One-cycle**: a taxa sobe até $\eta_\text{max}$ em cerca de 30% do treino e depois desce até quase zero {cite:p}`smith2019superconvergence`. Com esse *schedule*, algumas redes treinam com taxas maiores e em menos épocas.

O widget abaixo mostra a forma de cada *schedule*. Na versão on-line, você pode mudar a duração do *warmup* e do decaimento final, que são explicados a seguir.

:::{anywidget} ./widgets/otimizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "schedules", "titulo": "Formas de learning rate schedules"}
:::

:::{figure} figures/otimizacao/schedules_formas.png
:class: hidden
:width: 90%
Taxa de aprendizado ao longo de 1.000 passos com cinco *schedules*, como fração da taxa máxima. O *warmup* dura 5% do treino, e o decaimento final do *warmup-stable-decay* dura 20%.
:::

(lrs-warmup)=
## Warmup

No ***warmup***, a taxa começa perto de zero e cresce até $\eta_\text{max}$ nos primeiros passos, em geral em linha reta, durante 1% a 10% do treino. Depois, ela segue outro *schedule*, quase sempre o cosseno.

O *warmup* evita passos grandes demais no começo do treino, quando eles fazem mais estrago. Há três razões principais:

- No começo, os pesos são aleatórios, e os gradientes são grandes e mudam muito de um passo para o outro. Passos grandes nessa fase podem levar os pesos para uma região de onde o treino não se recupera.
- No Adam e no AdamW, a estimativa $\hat{\mathbf{v}}_t$ do segundo momento usa poucos gradientes nos primeiros passos e tem muito ruído. Se um valor de $\hat{\mathbf{v}}_t$ sai pequeno demais por acaso, o passo daquele peso fica enorme.
- Com lotes grandes, a taxa máxima também é grande, e o treino diverge sem *warmup* {cite:p}`goyal2017accurate`.

Os Transformers dependem muito do *warmup*: o artigo original já usava um *warmup* linear seguido de um decaimento {cite:p}`vaswani2017attention`. Hoje, *warmup* com decaimento cosseno é o padrão para treinar Transformers com AdamW.

(lrs-wsd)=
## Warmup-stable-decay

O decaimento cosseno tem uma limitação: a forma da curva depende do número total de passos $T$, que precisa ser escolhido antes do treino. Para treinar mais, é preciso recomeçar do zero. O ***warmup-stable-decay*** (WSD) {cite:p}`hu2024minicpm` divide o treino em três fases: *warmup*, uma fase longa com a taxa constante e um decaimento curto no fim, em geral de 10% a 20% do treino.

A fase constante não depende de $T$. Assim, o treino pode continuar a partir de qualquer ponto dela, e o decaimento só é feito quando um modelo final é necessário. Esse *schedule* é comum no pré-treino de modelos de linguagem, em que um treino pode durar semanas. O resultado mostra que boa parte da melhoria da perda acontece na fase de decaimento: a fase de taxa alta explora a superfície de perda, e o decaimento leva os pesos para o fundo da região encontrada.

(lrs-codigo)=
## Schedules no PyTorch

O módulo `torch.optim.lr_scheduler` tem os *schedules* mais comuns. Um *schedule* é criado sobre um otimizador e muda a taxa a cada chamada de `step()`. O `SequentialLR` junta dois *schedules*, por exemplo um *warmup* linear e um cosseno, e o `LambdaLR` aceita qualquer função do passo:

```{embed} #lrs-pytorch
```

Um erro comum é misturar a unidade de tempo. Na função acima, os números de passos contam lotes, e `schedule.step()` deve ser chamado depois de cada `otimizador.step()`. Se `schedule.step()` for chamado uma vez por época, o total também tem de ser contado em épocas.

(lrs-experimento)=
## Schedules na prática

Para comparar os *schedules*, treinamos a CNN do [experimento de Otimização](#otm-comparacao) no CIFAR-10 completo, com AdamW e $\eta_\text{max} = 2 \cdot 10^{-3}$, por 30 épocas e com 3 sementes, com cada um dos cinco *schedules* acima.

As curvas abaixo mostram quatro dos cinco *schedules*. Na versão on-line, você pode desmarcar configurações para comparar duas de cada vez.

:::{anywidget} ./widgets/regularizacao.mjs
:css: ./widgets/estilo.css
{"tipo": "curvas", "dados": "data/resultados/otimizacao/schedules.json", "metrica": "acc", "series": ["Constante", "Step decay", "Warmup + cosseno", "Warmup-stable-decay"], "titulo": "Efeito do schedule (AdamW, CIFAR-10 completo)"}
:::

:::{figure} figures/otimizacao/schedules_curvas.png
:class: hidden
:width: 100%
Perda de validação (esquerda) e acurácia de treino e de validação (direita) da CNN treinada com AdamW e cinco *schedules*. Média de 3 sementes.
:::

| Schedule | Treino | Validação | Perda de val. |
|---|---|---|---|
| Constante | 96,1% | 88,0% ± 1,1 | 0,374 |
| Step decay | 98,7% | 91,3% ± 0,2 | 0,264 |
| Cosseno | 99,7% | 91,5% ± 0,1 | 0,260 |
| Warmup + cosseno | 99,7% | 91,6% ± 0,2 | 0,255 |
| Warmup-stable-decay | 99,7% | **91,7% ± 0,1** | **0,252** |

Os resultados (média e desvio padrão de 3 sementes, no fim do treino) mostram:

- **Diminuir a taxa é o que mais importa.** Todos os *schedules* com decaimento terminam entre 91,3% e 91,7% de validação. Com a taxa constante, a validação fica em 88,0%, com uma variação grande entre as sementes, e a perda de validação fica oscilando entre 0,33 e 0,38 nas últimas 15 épocas, sem melhorar.
- **O ganho aparece na fase de decaimento.** No *step decay*, a acurácia de validação sobe de 87% para 91% logo depois da primeira queda da taxa, na época 16. No *warmup-stable-decay*, a validação fica perto da taxa constante até a época 24 (cerca de 87% a 89%) e sobe para 91,7% nas últimas 6 épocas, quando a taxa desce.
- **Entre os *schedules* com decaimento, não há um vencedor claro.** A diferença entre o cosseno, o *warmup* + cosseno e o *warmup-stable-decay* é de 0,2 ponto, perto da variação entre as sementes. O *warmup* também não fez diferença neste modelo: a CNN tem BatchNorm, o lote é pequeno e a taxa não é alta. O *warmup* é mais importante em Transformers, com lotes grandes e com taxas altas.

:::{tip} Notebook desta seção
[Abrir no Colab](https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/04_schedules.ipynb) · [Ver no GitHub](https://github.com/vhrique/anne_ptbr/blob/main/notebooks/otimizacao/04_schedules.ipynb)

O notebook cria os *schedules* com o PyTorch, gera a figura das formas e treina a CNN com cada um deles. Numa GPU T4 do Colab, ele levou cerca de 3 horas.
:::

## Recomendações práticas

- Use *warmup* linear em 1% a 5% dos passos e depois decaimento cosseno até perto de zero. É um bom padrão para quase todos os otimizadores e modelos.
- Escolha $\eta_\text{max}$ com uma busca curta em escala logarítmica. Mude o *schedule* só depois de escolher a taxa.
- Se o número de passos não é conhecido antes do treino, ou se você quer continuar treinando depois, use o *warmup-stable-decay*.
- Quando comparar dois modelos ou dois otimizadores, use o mesmo *schedule* nos dois. Um *schedule* ruim pode esconder a diferença entre eles.
