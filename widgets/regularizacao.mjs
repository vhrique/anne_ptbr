// Widgets interativos do capítulo de Regularização.
//
// Uso na página MyST:
//   :::{anywidget} ./widgets/regularizacao.mjs
//   :css: ./widgets/estilo.css
//   {"tipo": "curvas", "dados": "data/resultados/regularizacao/baseline.json"}
//   :::
//
// Tipos:
//   "curvas"        curvas reais de treino e validação, lidas de um JSON gerado pelos notebooks
//                   (opcional: "series": [nomes] para mostrar só algumas configurações)
//   "dropout-rede"  rede pequena em que o Dropout desliga neurônios ao acaso
//   "augmentation"  imagens do CIFAR-10 com flip, recorte, Cutout e Mixup aleatórios
//   "label-smoothing" alvo da entropia cruzada para um valor de ε escolhido
//
// Os JSON são lidos do repositório no GitHub (branch main), que é a mesma fonte do site.

const BASE_DADOS = "https://raw.githubusercontent.com/vhrique/anne_ptbr/main/";
const SVG_NS = "http://www.w3.org/2000/svg";
const CORES = ["var(--serie-1)", "var(--serie-2)", "var(--serie-3)", "var(--serie-4)"];

// ------------------------------------------------------------------ utilitários

function h(tag, atributos = {}, ...filhos) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(atributos)) {
    if (k === "texto") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  for (const f of filhos) if (f != null) el.append(f);
  return el;
}

function s(tag, atributos = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(atributos)) {
    if (k === "texto") el.textContent = v;
    else el.setAttribute(k, v);
  }
  return el;
}

const pct = (v) => (v * 100).toFixed(1).replace(".", ",") + "%";
const num = (v, d = 3) => v.toFixed(d).replace(".", ",");

// Segue o tema claro/escuro do site (classe "dark" no <html>) ou do sistema.
function acompanharTema(raiz) {
  const atualizar = () => {
    const html = document.documentElement;
    const escuro =
      html.classList.contains("dark") ||
      html.dataset.theme === "dark" ||
      (!html.classList.contains("light") &&
        html.dataset.theme !== "light" &&
        window.matchMedia("(prefers-color-scheme: dark)").matches);
    raiz.classList.toggle("escuro", escuro);
  };
  atualizar();
  const obs = new MutationObserver(atualizar);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme"] });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", atualizar);
  return () => {
    obs.disconnect();
    mq.removeEventListener("change", atualizar);
  };
}

function grupoBotoes(opcoes, inicial, aoMudar) {
  const grupo = h("div", { class: "grupo", role: "group" });
  const botoes = opcoes.map(([valor, rotulo]) =>
    h("button", {
      type: "button",
      "aria-pressed": String(valor === inicial),
      texto: rotulo,
      onclick: () => {
        botoes.forEach((b) => b.setAttribute("aria-pressed", String(b === botoesPorValor[valor])));
        aoMudar(valor);
      },
    })
  );
  const botoesPorValor = Object.fromEntries(opcoes.map(([v], i) => [v, botoes[i]]));
  grupo.append(...botoes);
  return grupo;
}

// ------------------------------------------------------------------ widget: curvas

function widgetCurvas(model, el) {
  const caminho = model.get("dados");
  const titulo = model.get("titulo");
  let metrica = model.get("metrica") ?? "perda";

  const raiz = h("div", { class: "anne-widget" });
  el.append(raiz);
  const pararTema = acompanharTema(raiz);
  if (titulo) raiz.append(h("div", { class: "titulo", texto: titulo }));
  const corpo = h("div", { class: "erro", texto: "Carregando os resultados…" });
  raiz.append(corpo);

  fetch(new URL(caminho, model.get("base") ?? BASE_DADOS))
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((dados) => {
      corpo.remove();
      montar(dados);
    })
    .catch(() => {
      corpo.textContent =
        "Os resultados deste experimento ainda não estão disponíveis. Execute o notebook para gerar as curvas.";
    });

  function montar(dados) {
    // A propriedade "series" (lista de nomes) escolhe as configurações mostradas, até 4.
    const escolha = model.get("series");
    const lista = escolha ? escolha.map((n) => dados.series.find((sr) => sr.nome === n)).filter(Boolean) : dados.series;
    const series = lista.map((sr, i) => ({ ...sr, cor: CORES[i % CORES.length], visivel: true }));
    const epocas = dados.epocas;
    const unica = series.length === 1;
    // Eixo horizontal: épocas (padrão) ou outro nome e escala log, definidos no JSON
    const eixo = { nome: "Época", escala: "linear", marcar_melhor: true, ...(dados.eixo ?? {}) };
    const logX = eixo.escala === "log";

    // Controles
    const controles = h("div", { class: "controles" });
    controles.append(
      grupoBotoes(
        [
          ["perda", "Perda"],
          ["acc", "Acurácia"],
        ],
        metrica,
        (v) => {
          metrica = v;
          desenhar();
        }
      )
    );
    if (!unica) {
      for (const sr of series) {
        const caixa = h("input", { type: "checkbox" });
        caixa.checked = true;
        caixa.addEventListener("change", () => {
          sr.visivel = caixa.checked;
          desenhar();
        });
        controles.append(h("label", {}, caixa, h("span", { class: "chip", style: `background:${sr.cor}` }), sr.nome));
      }
    }
    const botaoTabela = h("button", { type: "button", class: "solto", texto: "Mostrar tabela" });
    controles.append(botaoTabela);
    raiz.append(controles);

    // Área do gráfico
    const area = h("div", { style: "position:relative" });
    const W = 680, H = 300, M = { t: 12, r: unica ? 80 : 16, b: 36, l: 52 };
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
    const dica = h("div", { class: "dica" });
    area.append(svg, dica);
    raiz.append(area);

    const legenda = h("div", { class: "nota" });
    raiz.append(legenda);
    const tabela = h("div", { style: "display:none; overflow-x:auto" });
    raiz.append(tabela);
    botaoTabela.addEventListener("click", () => {
      const aberta = tabela.style.display !== "none";
      tabela.style.display = aberta ? "none" : "block";
      botaoTabela.textContent = aberta ? "Mostrar tabela" : "Esconder tabela";
    });
    montarTabela();

    function montarTabela() {
      const linhas = series.map((sr) => {
        const vp = sr.val_perda.media;
        const melhor = vp.indexOf(Math.min(...vp));
        const ultimo = epocas.length - 1;
        return h(
          "tr",
          {},
          h("td", { texto: sr.nome }),
          h("td", { texto: String(epocas[melhor]) }),
          h("td", { texto: pct(Math.max(...sr.val_acc.media)) }),
          h("td", { texto: pct(sr.treino_acc.media[ultimo]) }),
          h("td", { texto: pct(sr.val_acc.media[ultimo]) }),
          h("td", { texto: pct(sr.treino_acc.media[ultimo] - sr.val_acc.media[ultimo]) })
        );
      });
      tabela.append(
        h(
          "table",
          {},
          h(
            "thead",
            {},
            h(
              "tr",
              {},
              ...["Configuração", `${eixo.nome} da menor perda de val.`, "Melhor acurácia de val.", "Acurácia de treino (final)", "Acurácia de val. (final)", "Diferença (final)"].map((t) => h("th", { texto: t }))
            )
          ),
          h("tbody", {}, ...linhas)
        )
      );
    }

    function desenhar() {
      svg.replaceChildren();
      const visiveis = series.filter((sr) => sr.visivel);
      const chaveT = `treino_${metrica}`, chaveV = `val_${metrica}`;
      let ymax = 0, ymin = Infinity;
      for (const sr of visiveis)
        for (const k of [chaveT, chaveV])
          sr[k].media.forEach((v, i) => {
            ymax = Math.max(ymax, v + sr[k].desvio[i]);
            ymin = Math.min(ymin, v - sr[k].desvio[i]);
          });
      // Escala com passos "redondos" (0,1; 0,2; 0,25; 0,5; 1; 2...)
      if (metrica === "acc") ymax = 1;
      ymin = metrica === "acc" ? Math.max(0, ymin) : 0;
      const bruto = (ymax - ymin) / 5;
      const passoY = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5].find((p) => p >= bruto) ?? 10;
      ymin = Math.floor(ymin / passoY) * passoY;
      ymax = Math.ceil(ymax / passoY - 1e-9) * passoY;
      const tx = (e) => (logX ? Math.log10(e) : e);
      const x = (e) => M.l + ((tx(e) - tx(epocas[0])) / (tx(epocas.at(-1)) - tx(epocas[0]))) * (W - M.l - M.r);
      const y = (v) => H - M.b - ((v - ymin) / (ymax - ymin)) * (H - M.t - M.b);

      // Grade e eixos
      for (let v = ymin; v <= ymax + 1e-9; v += passoY) {
        svg.append(s("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: "var(--grade)" }));
        svg.append(s("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end", texto: metrica === "acc" ? Math.round(v * 100) + "%" : num(v, passoY < 0.5 ? 2 : 1) }));
      }
      let marcas;
      if (logX) {
        marcas = [];
        for (let d = 10 ** Math.ceil(Math.log10(epocas[0])); d <= epocas.at(-1); d *= 10) marcas.push(d);
      } else if (epocas.at(-1) > 500) {
        // Eixo em passos de treino: no máximo 7 marcas em valores redondos
        const passo = [100, 200, 500, 1000, 2000, 5000, 10000].find((p) => epocas.at(-1) / p <= 7) ?? 20000;
        marcas = [];
        for (let e = passo; e <= epocas.at(-1); e += passo) marcas.push(e);
      } else {
        const passo = epocas.length > 40 ? 10 : 5;
        marcas = epocas.filter((e) => e === 1 || e % passo === 0);
      }
      for (const e of marcas) {
        svg.append(s("text", { x: x(e), y: H - M.b + 16, "text-anchor": "middle", texto: e.toLocaleString("pt-BR") }));
      }
      svg.append(s("text", { x: (M.l + W - M.r) / 2, y: H - 2, "text-anchor": "middle", texto: logX ? `${eixo.nome} (escala log)` : eixo.nome }));

      // Diferença entre treino e validação (só com uma série)
      if (unica && visiveis.length) {
        const sr = visiveis[0];
        const ida = epocas.map((e, i) => `${x(e)},${y(sr[chaveT].media[i])}`);
        const volta = epocas.map((e, i) => `${x(e)},${y(sr[chaveV].media[i])}`).reverse();
        svg.append(s("polygon", { points: [...ida, ...volta].join(" "), fill: sr.cor, opacity: 0.1 }));
      }

      // Época com menor perda de validação
      for (const sr of eixo.marcar_melhor ? visiveis : []) {
        const vp = sr.val_perda.media;
        const melhor = epocas[vp.indexOf(Math.min(...vp))];
        svg.append(s("line", { x1: x(melhor), x2: x(melhor), y1: M.t, y2: H - M.b, stroke: sr.cor, "stroke-dasharray": "1 3", "stroke-width": 1.5 }));
        if (unica) svg.append(s("text", { x: x(melhor) + 4, y: M.t + 10, texto: `menor perda de validação (${eixo.nome.toLowerCase()} ${melhor})` }));
      }

      // Curvas: validação contínua, treino tracejada; faixa = desvio padrão
      for (const sr of visiveis) {
        for (const [k, tracejado] of [[chaveT, true], [chaveV, false]]) {
          const m = sr[k].media, d = sr[k].desvio;
          const faixa = [
            ...epocas.map((e, i) => `${x(e)},${y(m[i] + d[i])}`),
            ...epocas.map((e, i) => `${x(e)},${y(m[i] - d[i])}`).reverse(),
          ];
          svg.append(s("polygon", { points: faixa.join(" "), fill: sr.cor, opacity: 0.12 }));
          svg.append(
            s("polyline", {
              points: epocas.map((e, i) => `${x(e)},${y(m[i])}`).join(" "),
              fill: "none",
              stroke: sr.cor,
              "stroke-width": 2,
              "stroke-linejoin": "round",
              "stroke-dasharray": tracejado ? "6 4" : "none",
            })
          );
        }
      }

      // Rótulos diretos no fim das curvas (com várias séries, a legenda acima identifica as cores)
      const rotulos = [];
      if (unica)
        for (const sr of visiveis)
          for (const [k, nome] of [[chaveT, "treino"], [chaveV, "validação"]])
            rotulos.push({ y: y(sr[k].media.at(-1)), texto: nome, cor: sr.cor });
      rotulos.sort((a, b) => a.y - b.y);
      for (let i = 1; i < rotulos.length; i++) rotulos[i].y = Math.max(rotulos[i].y, rotulos[i - 1].y + 13);
      for (const r of rotulos) {
        svg.append(s("circle", { cx: W - M.r + 6, cy: r.y - 4, r: 3, fill: r.cor }));
        svg.append(s("text", { x: W - M.r + 12, y: r.y, texto: r.texto }));
      }

      // Camada de interação: linha vertical e dica
      const cursor = s("line", { y1: M.t, y2: H - M.b, stroke: "var(--texto-2)", "stroke-width": 1, visibility: "hidden" });
      svg.append(cursor);
      const alvo = s("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: "transparent" });
      svg.append(alvo);
      const mover = (ev) => {
        const caixa = svg.getBoundingClientRect();
        const px = ((ev.clientX - caixa.left) / caixa.width) * W;
        let i = 0;
        for (let j = 1; j < epocas.length; j++) if (Math.abs(x(epocas[j]) - px) < Math.abs(x(epocas[i]) - px)) i = j;
        cursor.setAttribute("x1", x(epocas[i]));
        cursor.setAttribute("x2", x(epocas[i]));
        cursor.setAttribute("visibility", "visible");
        const fmt = metrica === "acc" ? pct : (v) => num(v);
        dica.replaceChildren(h("div", { style: "font-weight:600", texto: `${eixo.nome} ${epocas[i].toLocaleString("pt-BR")}` }));
        for (const sr of visiveis) {
          dica.append(
            h(
              "div",
              {},
              h("span", { class: "chip", style: `background:${sr.cor}; margin-right:6px; vertical-align:middle` }),
              `${unica ? "" : sr.nome + ": "}treino ${fmt(sr[chaveT].media[i])} · validação ${fmt(sr[chaveV].media[i])}`
            )
          );
        }
        dica.style.display = "block";
        const xPx = (x(epocas[i]) / W) * caixa.width;
        dica.style.left = `${Math.min(xPx + 12, caixa.width - dica.offsetWidth - 4)}px`;
        dica.style.top = `8px`;
      };
      alvo.addEventListener("pointermove", mover);
      alvo.addEventListener("pointerdown", mover);
      alvo.addEventListener("pointerleave", () => {
        cursor.setAttribute("visibility", "hidden");
        dica.style.display = "none";
      });

      svg.setAttribute("aria-label", `Curvas de ${metrica === "acc" ? "acurácia" : "perda"} por ${eixo.nome.toLowerCase()}, treino e validação`);
      legenda.textContent =
        "Linha contínua: validação. Linha tracejada: treino. Faixa clara: desvio padrão entre " +
        `${dados.config.sementes.length} sementes. ${unica ? "Área sombreada: diferença entre treino e validação. " : ""}` +
        `Dados: ${dados.descricao} (${dados.ambiente.dispositivo}).`;
    }

    desenhar();
  }

  return pararTema;
}

// ------------------------------------------------------------------ widget: dropout-rede

function widgetDropoutRede(model, el) {
  const camadas = model.get("camadas") ?? [4, 6, 6, 3];
  let p = model.get("p") ?? 0.5;
  let modo = "treino";
  let mascara = [];
  let timer = null;

  const raiz = h("div", { class: "anne-widget" });
  el.append(raiz);
  const pararTema = acompanharTema(raiz);

  const rotuloP = h("span", { texto: `p = ${num(p, 1)}` });
  const deslizador = h("input", { type: "range", min: "0", max: "0.9", step: "0.1", value: String(p), "aria-label": "Probabilidade de desligar um neurônio" });
  deslizador.addEventListener("input", () => {
    p = Number(deslizador.value);
    rotuloP.textContent = `p = ${num(p, 1)}`;
    sortear();
  });
  const botaoSortear = h("button", { type: "button", class: "solto", texto: "Nova máscara", onclick: () => sortear() });
  const botaoAnimar = h("button", { type: "button", class: "solto", "aria-pressed": "false", texto: "Animar" });
  botaoAnimar.addEventListener("click", () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
      botaoAnimar.textContent = "Animar";
      botaoAnimar.setAttribute("aria-pressed", "false");
    } else {
      timer = setInterval(sortear, 1200);
      botaoAnimar.textContent = "Parar";
      botaoAnimar.setAttribute("aria-pressed", "true");
    }
  });
  const grupoModo = grupoBotoes(
    [
      ["treino", "Treino"],
      ["inferencia", "Inferência"],
    ],
    modo,
    (v) => {
      modo = v;
      botaoSortear.disabled = v !== "treino";
      botaoAnimar.disabled = v !== "treino";
      desenhar();
    }
  );

  raiz.append(
    h("div", { class: "controles" }, grupoModo, h("label", {}, "Probabilidade de desligar", deslizador, rotuloP), botaoSortear, botaoAnimar)
  );

  const W = 560, H = 280;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Rede neural com Dropout nas camadas ocultas" });
  raiz.append(svg);
  const info = h("div", { class: "info" });
  raiz.append(info);
  raiz.append(
    h("div", {
      class: "nota",
      texto: "O Dropout só age nas camadas ocultas. Neurônios desligados (cinza) não enviam nem recebem sinal neste passo de treino.",
    })
  );

  const posicoes = camadas.map((n, c) =>
    Array.from({ length: n }, (_, i) => ({ x: 60 + (c * (W - 120)) / (camadas.length - 1), y: H / 2 + (i - (n - 1) / 2) * 40 }))
  );
  const ocultas = (c) => c > 0 && c < camadas.length - 1;

  function sortear() {
    mascara = camadas.map((n, c) => Array.from({ length: n }, () => !ocultas(c) || Math.random() >= p));
    // Garante pelo menos um neurônio ativo por camada, para a rede continuar conectada
    mascara.forEach((m, c) => {
      if (ocultas(c) && !m.some(Boolean)) m[Math.floor(Math.random() * m.length)] = true;
    });
    desenhar();
  }

  function desenhar() {
    svg.replaceChildren();
    const ativo = (c, i) => modo === "inferencia" || mascara[c][i];
    for (let c = 0; c < camadas.length - 1; c++)
      for (let i = 0; i < camadas[c]; i++)
        for (let j = 0; j < camadas[c + 1]; j++) {
          const on = ativo(c, i) && ativo(c + 1, j);
          const a = posicoes[c][i], b = posicoes[c + 1][j];
          svg.append(s("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: on ? "var(--serie-1)" : "var(--grade)", "stroke-width": on ? 1.2 : 0.8, opacity: on ? 0.55 : 1 }));
        }
    camadas.forEach((n, c) =>
      posicoes[c].forEach((pt, i) => {
        const on = ativo(c, i);
        svg.append(s("circle", { cx: pt.x, cy: pt.y, r: 13, fill: on ? "var(--serie-1)" : "var(--superficie)", stroke: on ? "var(--superficie)" : "var(--neutro)", "stroke-width": 2 }));
        if (!on) {
          svg.append(s("line", { x1: pt.x - 6, y1: pt.y - 6, x2: pt.x + 6, y2: pt.y + 6, stroke: "var(--neutro)", "stroke-width": 2 }));
          svg.append(s("line", { x1: pt.x - 6, y1: pt.y + 6, x2: pt.x + 6, y2: pt.y - 6, stroke: "var(--neutro)", "stroke-width": 2 }));
        }
      })
    );
    const nomes = camadas.map((_, c) => (c === 0 ? "entrada" : c === camadas.length - 1 ? "saída" : `oculta ${c}`));
    nomes.forEach((nome, c) => svg.append(s("text", { x: posicoes[c][0].x, y: H - 4, "text-anchor": "middle", texto: nome })));

    const totalOcultos = camadas.filter((_, c) => ocultas(c)).reduce((a, b) => a + b, 0);
    if (modo === "treino") {
      const ativos = mascara.filter((_, c) => ocultas(c)).flat().filter(Boolean).length;
      const escala = p < 1 ? 1 / (1 - p) : Infinity;
      info.textContent =
        `Neurônios ocultos ativos: ${ativos} de ${totalOcultos}. ` +
        `Cada saída ativa é multiplicada por 1/(1 − p) = ${num(escala, 2)}. ` +
        `Há 2^${totalOcultos} = ${(2 ** totalOcultos).toLocaleString("pt-BR")} sub-redes possíveis.`;
    } else {
      info.textContent =
        "Na inferência, todos os neurônios ficam ativos e não há escala: a rede completa aproxima a média das sub-redes treinadas.";
    }
  }

  sortear();
  return () => {
    if (timer) clearInterval(timer);
    pararTema();
  };
}

// ------------------------------------------------------------------ ponto de entrada (anywidget)

// ------------------------------------------------------------------ widget: augmentation

// Imagens do CIFAR-10 com transformações aleatórias, como no treino com data augmentation.
function widgetAugmentation(model, el) {
  const caminho = model.get("dados") ?? "data/resultados/regularizacao/amostras_cifar.json";
  const titulo = model.get("titulo");
  const N = 6, LADO = 32, ESCALA = 3;
  const CINZA = "rgb(125,123,114)"; // cor média do CIFAR-10: o zero depois da normalização
  const tr = { airplane: "avião", automobile: "automóvel", bird: "pássaro", cat: "gato", deer: "cervo", dog: "cachorro", frog: "sapo", horse: "cavalo", ship: "navio", truck: "caminhão" };

  const raiz = h("div", { class: "anne-widget" });
  el.append(raiz);
  const pararTema = acompanharTema(raiz);
  if (titulo) raiz.append(h("div", { class: "titulo", texto: titulo }));
  const corpo = h("div", { class: "erro", texto: "Carregando as imagens…" });
  raiz.append(corpo);

  const opcoes = { flip: true, recorte: true, cutout: false, mixup: false };

  fetch(new URL(caminho, model.get("base") ?? BASE_DADOS))
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((dados) =>
      Promise.all(
        dados.imagens.map(
          (im) =>
            new Promise((ok, falha) => {
              const img = new Image();
              img.onload = () => ok({ img, classe: tr[im.classe] ?? im.classe });
              img.onerror = falha;
              img.src = im.png;
            })
        )
      )
    )
    .then((imagens) => {
      corpo.remove();
      montar(imagens);
    })
    .catch(() => {
      corpo.textContent = "As imagens de exemplo ainda não estão disponíveis.";
    });

  function montar(imagens) {
    const controles = h("div", { class: "controles" });
    for (const [chave, rotulo] of [["flip", "Flip horizontal"], ["recorte", "Recorte (até 4 px)"], ["cutout", "Cutout (16×16)"], ["mixup", "Mixup"]]) {
      const caixa = h("input", { type: "checkbox" });
      caixa.checked = opcoes[chave];
      caixa.addEventListener("change", () => {
        opcoes[chave] = caixa.checked;
        desenhar();
      });
      controles.append(h("label", {}, caixa, rotulo));
    }
    controles.append(h("button", { type: "button", class: "solto", texto: "Sortear de novo", onclick: () => desenhar() }));
    raiz.append(controles);

    const grade = h("div", { style: `display:grid; grid-template-columns:auto repeat(${N}, 1fr); gap:6px; align-items:center` });
    raiz.append(grade);
    const telas = { original: [], aumentada: [] };
    const legendas = [];
    for (const linha of ["original", "aumentada"]) {
      grade.append(h("div", { class: "nota", style: "margin:0", texto: linha === "original" ? "Original" : "Aumentada" }));
      for (let i = 0; i < N; i++) {
        const c = h("canvas", { width: LADO * ESCALA, height: LADO * ESCALA, style: "width:100%; max-width:96px; image-rendering:pixelated; border-radius:4px" });
        const celula = h("div", { style: "display:flex; flex-direction:column; align-items:center; gap:2px" }, c);
        if (linha === "aumentada") {
          const leg = h("div", { class: "nota", style: "margin:0; font-size:11px; text-align:center; min-height:2.6em" });
          celula.append(leg);
          legendas.push(leg);
        }
        telas[linha].push(c);
        grade.append(celula);
      }
    }
    const nota = h("div", { class: "nota" });
    nota.textContent =
      "A cada época, a rede vê uma versão nova de cada imagem. O rótulo continua o mesmo, exceto no Mixup, em que o rótulo também é misturado. " +
      "As áreas cinzas têm a cor média do conjunto de dados.";
    raiz.append(nota);

    const aux = document.createElement("canvas");
    aux.width = aux.height = LADO;
    const cx = aux.getContext("2d");

    function ampliar(destino) {
      const g = destino.getContext("2d");
      g.imageSmoothingEnabled = false;
      g.clearRect(0, 0, destino.width, destino.height);
      g.drawImage(aux, 0, 0, destino.width, destino.height);
    }

    function desenhar() {
      for (let i = 0; i < N; i++) {
        const { img, classe } = imagens[i];
        cx.setTransform(1, 0, 0, 1, 0, 0);
        cx.globalAlpha = 1;
        cx.drawImage(img, 0, 0);
        ampliar(telas.original[i]);

        // Augmentation
        cx.fillStyle = CINZA;
        cx.fillRect(0, 0, LADO, LADO);
        const espelhar = opcoes.flip && Math.random() < 0.5;
        const dx = opcoes.recorte ? Math.floor(Math.random() * 9) - 4 : 0;
        const dy = opcoes.recorte ? Math.floor(Math.random() * 9) - 4 : 0;
        const desenharImagem = (im) => {
          cx.save();
          if (espelhar) cx.setTransform(-1, 0, 0, 1, LADO, 0);
          cx.drawImage(im, espelhar ? -dx : dx, dy);
          cx.restore();
        };
        desenharImagem(img);
        let texto = classe;
        if (opcoes.mixup) {
          let j = Math.floor(Math.random() * (imagens.length - 1));
          if (j >= i) j += 1;
          const peso = Math.random(); // Beta(1, 1) é a distribuição uniforme
          cx.globalAlpha = 1 - peso;
          desenharImagem(imagens[j].img);
          cx.globalAlpha = 1;
          texto = `${Math.round(peso * 100)}% ${classe} + ${Math.round((1 - peso) * 100)}% ${imagens[j].classe}`;
        }
        if (opcoes.cutout) {
          const cy = Math.floor(Math.random() * LADO), cxp = Math.floor(Math.random() * LADO);
          cx.fillStyle = CINZA;
          cx.fillRect(cxp - 8, cy - 8, 16, 16);
        }
        ampliar(telas.aumentada[i]);
        legendas[i].textContent = texto;
      }
    }
    desenhar();
  }

  return pararTema;
}

// ------------------------------------------------------------------ widget: label-smoothing

// Alvo da entropia cruzada com label smoothing: 1 − ε + ε/K na classe certa e ε/K nas outras.
function widgetLabelSmoothing(model, el) {
  const titulo = model.get("titulo");
  const classes = ["avião", "automóvel", "pássaro", "gato", "cervo", "cachorro", "sapo", "cavalo", "navio", "caminhão"];
  const certa = 3;
  let epsilon = model.get("epsilon") ?? 0.1;

  const raiz = h("div", { class: "anne-widget" });
  el.append(raiz);
  const pararTema = acompanharTema(raiz);
  if (titulo) raiz.append(h("div", { class: "titulo", texto: titulo }));

  const valor = h("span", { style: "min-width:3.5em; display:inline-block; font-variant-numeric:tabular-nums" });
  const faixa = h("input", { type: "range", min: "0", max: "0.5", step: "0.01", "aria-label": "Valor de ε" });
  faixa.value = String(epsilon);
  faixa.addEventListener("input", () => {
    epsilon = Number(faixa.value);
    desenhar();
  });
  raiz.append(h("div", { class: "controles" }, h("label", {}, "ε =", faixa, valor)));

  const W = 680, H = 230, M = { t: 18, r: 10, b: 42, l: 46 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  raiz.append(svg);
  const nota = h("div", { class: "nota" });
  raiz.append(nota);

  function desenhar() {
    svg.replaceChildren();
    const K = classes.length;
    const alvo = classes.map((_, i) => (i === certa ? 1 - epsilon + epsilon / K : epsilon / K));
    const y = (v) => H - M.b - v * (H - M.t - M.b);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(s("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: "var(--grade)" }));
      svg.append(s("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end", texto: num(v, 2) }));
    }
    const larg = (W - M.l - M.r) / K;
    alvo.forEach((v, i) => {
      const x = M.l + i * larg + 4;
      const alt = Math.max(0, H - M.b - y(v));
      svg.append(s("rect", { x, y: y(v), width: larg - 8, height: alt, rx: 3, fill: i === certa ? "var(--serie-1)" : "var(--serie-2)" }));
      svg.append(s("text", { x: x + (larg - 8) / 2, y: y(v) - 4, "text-anchor": "middle", texto: num(v, 3) }));
      svg.append(s("text", { x: x + (larg - 8) / 2, y: H - M.b + 16, "text-anchor": "middle", texto: classes[i] }));
    });
    svg.setAttribute("aria-label", `Alvo com label smoothing, ε = ${num(epsilon, 2)}`);
    valor.textContent = num(epsilon, 2);
    nota.textContent =
      `Alvo de uma imagem de gato com K = ${K} classes. A classe certa recebe 1 − ε + ε/K = ${num(alvo[certa], 3)}, ` +
      `e cada uma das outras recebe ε/K = ${num(epsilon / K, 3)}. Com ε = 0, o alvo é o one-hot comum.`;
  }
  desenhar();
  return pararTema;
}

export default {
  render({ model, el }) {
    const tipo = model.get("tipo");
    if (tipo === "curvas") return widgetCurvas(model, el);
    if (tipo === "dropout-rede") return widgetDropoutRede(model, el);
    if (tipo === "augmentation") return widgetAugmentation(model, el);
    if (tipo === "label-smoothing") return widgetLabelSmoothing(model, el);
    el.textContent = `Widget desconhecido: ${tipo}`;
  },
};
