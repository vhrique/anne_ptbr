// Widgets interativos do capítulo Destilação e Auto-destilação.
//
// Uso na página MyST:
//   :::{anywidget} ./widgets/destilacao.mjs
//   :css: ./widgets/estilo.css
//   {"tipo": "temperatura", "dados": "data/resultados/destilacao/soft_labels.json"}
//   :::
//
// Tipos:
//   "temperatura"   soft labels de um professor real para uma imagem e uma temperatura escolhidas
//   "ema"           um peso do aluno (com ruído) e o mesmo peso do professor, para um valor de β
//
// As curvas de treino usam o tipo "curvas" de regularizacao.mjs. O MyST copia cada módulo
// separadamente, sem resolver imports relativos: por isso, os utilitários estão repetidos aqui.

const BASE_DADOS = "https://raw.githubusercontent.com/vhrique/anne_ptbr/main/";
const SVG_NS = "http://www.w3.org/2000/svg";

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

function criarRaiz(model, el) {
  const raiz = h("div", { class: "anne-widget" });
  el.append(raiz);
  const parar = acompanharTema(raiz);
  const titulo = model.get("titulo");
  if (titulo) raiz.append(h("div", { class: "titulo", texto: titulo }));
  return [raiz, parar];
}

// Controle deslizante que percorre uma lista de valores.
function faixaDeValores(rotulo, valores, inicial, formatar, aoMudar) {
  const texto = h("span", { style: "min-width:3.5em; display:inline-block; font-variant-numeric:tabular-nums" });
  const faixa = h("input", { type: "range", min: "0", max: String(valores.length - 1), step: "1", "aria-label": rotulo });
  const atualizar = () => {
    const v = valores[Number(faixa.value)];
    texto.textContent = formatar(v);
    faixa.setAttribute("aria-valuetext", formatar(v));
    return v;
  };
  faixa.value = String(Math.max(0, valores.indexOf(inicial)));
  faixa.addEventListener("input", () => aoMudar(atualizar()));
  atualizar();
  return h("label", {}, `${rotulo} =`, faixa, texto);
}

// ------------------------------------------------------------------ widget: temperatura

function softmax(logits, T) {
  const maior = Math.max(...logits);
  const e = logits.map((z) => Math.exp((z - maior) / T));
  const soma = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / soma);
}

function widgetTemperatura(model, el) {
  const [raiz, parar] = criarRaiz(model, el);
  const corpo = h("div", { class: "erro", texto: "Carregando as saídas do professor…" });
  raiz.append(corpo);

  fetch(new URL(model.get("dados"), model.get("base") ?? BASE_DADOS))
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((dados) => {
      corpo.remove();
      montar(dados);
    })
    .catch((e) => {
      corpo.textContent = `Não foi possível carregar os dados (${e.message}).`;
    });

  function montar({ classes, amostras }) {
    let atual = Math.min(model.get("amostra") ?? 3, amostras.length - 1);
    let T = model.get("T") ?? 4;

    const botoes = amostras.map((a, i) =>
      h("button", {
        type: "button", "aria-label": `Imagem: ${a.classe}`, title: a.classe,
        style: "padding:4px; line-height:0",
        onclick: () => { atual = i; desenhar(); },
      }, h("img", { src: `data:image/png;base64,${a.png}`, alt: a.classe, width: "36", height: "36", style: "image-rendering:pixelated; margin:0" }))
    );
    raiz.append(h("div", { class: "controles" }, h("div", { class: "grupo", role: "group", style: "flex-wrap:wrap" }, ...botoes)));
    raiz.append(h("div", { class: "controles" },
      faixaDeValores("T", [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20], T, (v) => num(v, v % 1 ? 1 : 0), (v) => { T = v; desenhar(); })));

    const W = 680, H = 230, M = { t: 18, r: 10, b: 42, l: 46 };
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
    const nota = h("div", { class: "nota" });
    raiz.append(svg, nota);

    function desenhar() {
      svg.replaceChildren();
      botoes.forEach((b, i) => {
        b.setAttribute("aria-pressed", String(i === atual));
        b.style.boxShadow = i === atual ? "inset 0 0 0 3px var(--serie-1)" : "none";
      });
      const { classe, logits } = amostras[atual];
      const p = softmax(logits, T);
      const y = (v) => H - M.b - v * (H - M.t - M.b);
      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        svg.append(s("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: "var(--grade)" }));
        svg.append(s("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end", texto: num(v, 2) }));
      }
      const larg = (W - M.l - M.r) / classes.length;
      p.forEach((v, i) => {
        const x = M.l + i * larg + 4;
        svg.append(s("rect", { x, y: y(v), width: larg - 8, height: Math.max(0, H - M.b - y(v)), rx: 3,
          fill: classes[i] === classe ? "var(--serie-1)" : "var(--serie-2)" }));
        svg.append(s("text", { x: x + (larg - 8) / 2, y: y(v) - 4, "text-anchor": "middle", texto: num(v, 3) }));
        svg.append(s("text", { x: x + (larg - 8) / 2, y: H - M.b + 16, "text-anchor": "middle", texto: classes[i] }));
      });
      const ordem = p.map((v, i) => [v, classes[i]]).sort((a, b) => b[0] - a[0]);
      const entropia = -p.reduce((acc, v) => acc + (v > 0 ? v * Math.log(v) : 0), 0) / Math.log(classes.length);
      svg.setAttribute("aria-label", `Saída do professor para uma imagem de ${classe} com T = ${num(T, 1)}`);
      nota.textContent =
        `Imagem de ${classe}. As duas classes mais prováveis para o professor são ${ordem[0][1]} (${pct(ordem[0][0])}) e ` +
        `${ordem[1][1]} (${pct(ordem[1][0])}). A entropia é ${pct(entropia)} da máxima: quanto maior o T, mais uniforme é a distribuição.`;
    }
    desenhar();
  }
  return parar;
}

// ------------------------------------------------------------------ widget: ema

// Gerador pseudoaleatório com semente (mulberry32): a trajetória é a mesma em todas as visitas.
function aleatorio(semente) {
  return () => {
    semente = (semente + 0x6d2b79f5) | 0;
    let t = Math.imul(semente ^ (semente >>> 15), 1 | semente);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function widgetEma(model, el) {
  const [raiz, parar] = criarRaiz(model, el);
  const PASSOS = 600;
  let beta = model.get("beta") ?? 0.98;

  // Peso do aluno: sobe de 0 para perto de 1, com ruído como o do gradiente estocástico
  const rng = aleatorio(7);
  const aluno = [];
  let ruido = 0;
  for (let t = 0; t <= PASSOS; t++) {
    aluno.push(1 - Math.exp(-t / 90) + ruido);
    ruido = 0.7 * ruido + 0.13 * (rng() + rng() + rng() - 1.5);
  }

  raiz.append(h("div", { class: "controles" },
    faixaDeValores("β", [0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999], beta, (v) => String(v).replace(".", ","), (v) => { beta = v; desenhar(); })));
  const W = 680, H = 250, M = { t: 24, r: 12, b: 36, l: 46 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const nota = h("div", { class: "nota" });
  raiz.append(svg, nota);
  const yMin = -0.3, yMax = 1.4;
  const x = (t) => M.l + (t / PASSOS) * (W - M.l - M.r);
  const y = (v) => H - M.b - ((v - yMin) / (yMax - yMin)) * (H - M.t - M.b);
  const linha = (vs) => vs.map((v, t) => `${t ? "L" : "M"}${x(t).toFixed(1)},${y(v).toFixed(1)}`).join("");

  function desenhar() {
    svg.replaceChildren();
    const professor = [aluno[0]];
    for (let t = 1; t <= PASSOS; t++) professor.push(beta * professor[t - 1] + (1 - beta) * aluno[t]);
    for (const v of [0, 0.5, 1]) {
      svg.append(s("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: "var(--grade)" }));
      svg.append(s("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end", texto: num(v, 1) }));
    }
    for (let t = 0; t <= PASSOS; t += 100) svg.append(s("text", { x: x(t), y: H - M.b + 16, "text-anchor": "middle", texto: String(t) }));
    svg.append(s("text", { x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle", texto: "Passo" }));
    svg.append(s("path", { d: linha(aluno), fill: "none", stroke: "var(--serie-2)", "stroke-width": 1, opacity: 0.7 }));
    svg.append(s("path", { d: linha(professor), fill: "none", stroke: "var(--serie-1)", "stroke-width": 2.5 }));
    [["Aluno", "var(--serie-2)"], ["Professor (EMA)", "var(--serie-1)"]].forEach(([nome, cor], i) => {
      svg.append(s("rect", { x: M.l + 8 + i * 80, y: 6, width: 14, height: 4, fill: cor }));
      svg.append(s("text", { x: M.l + 27 + i * 80, y: 12, texto: nome }));
    });
    svg.setAttribute("aria-label", `Peso do aluno e do professor por passo, com β = ${beta}`);
    const janela = Math.round(1 / (1 - beta));
    nota.textContent = beta === 0
      ? "Com β = 0, o professor é uma cópia do aluno em cada passo."
      : `Com este β, o professor é uma média dos últimos passos do aluno (cerca de ${janela.toLocaleString("pt-BR")}). ` +
        "Um β maior dá um professor mais estável, mas mais atrasado. A trajetória do aluno é simulada.";
  }
  desenhar();
  return parar;
}

export default {
  render({ model, el }) {
    const tipo = model.get("tipo");
    if (tipo === "temperatura") return widgetTemperatura(model, el);
    if (tipo === "ema") return widgetEma(model, el);
    el.textContent = `Widget desconhecido: ${tipo}`;
  },
};
