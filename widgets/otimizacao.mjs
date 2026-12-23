// Widgets interativos dos capítulos Otimização e Learning Rate Schedules.
//
// Uso na página MyST:
//   :::{anywidget} ./widgets/otimizacao.mjs
//   :css: ./widgets/estilo.css
//   {"tipo": "trajetorias", "funcao": "ravina"}
//   :::
//
// Tipos:
//   "trajetorias"    caminho de SGD, Momentum, RMSProp e Adam numa função de duas variáveis
//   "newton-schulz"  valores singulares de uma matriz durante as iterações de Newton–Schulz (Muon)
//   "schedules"      formas de learning rate schedules, com warmup e decaimento ajustáveis
//
// Os três widgets calculam tudo no navegador. As curvas de treino usam o tipo "curvas"
// de regularizacao.mjs. O MyST copia cada módulo separadamente, sem resolver imports
// relativos: por isso, os utilitários estão repetidos aqui.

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

const num = (v, d = 3) => v.toFixed(d).replace(".", ",");
const fmtTaxa = (v) => String(v).replace(".", ",");
const SOBRESCRITO = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
// Valor da função: decimal ou notação científica (3,3·10⁻⁵) para valores pequenos.
const valorF = (v) => {
  if (v >= 1e-3) return num(v, 4);
  const [m, e] = v.toExponential(1).split("e");
  return `${m.replace(".", ",")}·10${[...String(Number(e))].map((c) => SOBRESCRITO[c]).join("")}`;
};

// Segue o tema claro/escuro do site (classe "dark" no <html>) ou do sistema.
function acompanharTema(raiz, aoMudar) {
  const atualizar = () => {
    const html = document.documentElement;
    const escuro =
      html.classList.contains("dark") ||
      html.dataset.theme === "dark" ||
      (!html.classList.contains("light") &&
        html.dataset.theme !== "light" &&
        window.matchMedia("(prefers-color-scheme: dark)").matches);
    const mudou = raiz.classList.contains("escuro") !== escuro;
    raiz.classList.toggle("escuro", escuro);
    if (mudou && aoMudar) aoMudar();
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

function criarRaiz(model, el, aoMudarTema) {
  const raiz = h("div", { class: "anne-widget" });
  el.append(raiz);
  const parar = acompanharTema(raiz, () => aoMudarTema && aoMudarTema());
  const titulo = model.get("titulo");
  if (titulo) raiz.append(h("div", { class: "titulo", texto: titulo }));
  return [raiz, parar];
}

function grupoBotoes(opcoes, inicial, aoMudar) {
  const grupo = h("div", { class: "grupo", role: "group" });
  const botoes = opcoes.map(([valor, rotulo]) => {
    const b = h("button", { type: "button", "aria-pressed": String(valor === inicial), texto: rotulo });
    b.addEventListener("click", () => {
      for (const o of botoes) o.setAttribute("aria-pressed", String(o === b));
      aoMudar(valor);
    });
    return b;
  });
  grupo.append(...botoes);
  return grupo;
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

function caixa(rotulo, marcada, cor, aoMudar) {
  const c = h("input", { type: "checkbox" });
  c.checked = marcada;
  c.addEventListener("change", () => aoMudar(c.checked));
  return h("label", {}, c, cor ? h("span", { class: "chip", style: `background:${cor}` }) : null, rotulo);
}

// Converte uma cor CSS (hex ou rgb) em [r, g, b].
function rgb(cor) {
  cor = cor.trim();
  if (cor.startsWith("#")) {
    const v = cor.length === 4 ? cor.slice(1).split("").map((c) => c + c).join("") : cor.slice(1);
    return [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16));
  }
  const m = cor.match(/\d+(\.\d+)?/g);
  return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
}

// ------------------------------------------------------------------ widget: trajetórias

// Funções de duas variáveis: valor, gradiente, região mostrada, ponto inicial e mínimo.
const FUNCOES = {
  ravina: {
    nome: "Ravina",
    f: (x, y) => 0.05 * x * x + y * y,
    g: (x, y) => [0.1 * x, 2 * y],
    x: [-5, 5], y: [-2.5, 2.5], inicio: [-4.5, 1.8], minimo: [0, 0],
    taxa: 0.1,
  },
  rosenbrock: {
    nome: "Rosenbrock",
    f: (x, y) => (1 - x) ** 2 + 20 * (y - x * x) ** 2,
    g: (x, y) => [-2 * (1 - x) - 80 * x * (y - x * x), 40 * (y - x * x)],
    x: [-2, 2], y: [-1, 3], inicio: [-1.5, 2.5], minimo: [1, 1],
    taxa: 0.01,
  },
};

const OTIMIZADORES = [
  { id: "sgd", nome: "SGD" },
  { id: "momentum", nome: "Momentum (β = 0,9)" },
  { id: "rmsprop", nome: "RMSProp (ρ = 0,9)" },
  { id: "adam", nome: "Adam" },
];

// Ruído gaussiano com semente fixa, para simular o gradiente de um mini-batch.
function gerador(semente) {
  let a = semente >>> 0;
  const unif = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(unif() + 1e-12)) * Math.cos(2 * Math.PI * unif());
}

// Mesmas regras de atualização dos notebooks (sem weight decay).
function trajetoria(fn, id, taxa, passos, ruido) {
  let [x, y] = fn.inicio;
  const pts = [[x, y]];
  let m = [0, 0], v = [0, 0];
  const aleatorio = gerador(7);
  for (let t = 1; t <= passos; t++) {
    let g = fn.g(x, y);
    if (ruido) g = g.map((gi) => gi + ruido * (1 + Math.abs(gi)) * aleatorio());
    let passo;
    if (id === "sgd") passo = g.map((gi) => taxa * gi);
    else if (id === "momentum") {
      m = m.map((mi, i) => 0.9 * mi + g[i]);
      passo = m.map((mi) => taxa * mi);
    } else if (id === "rmsprop") {
      v = v.map((vi, i) => 0.9 * vi + 0.1 * g[i] * g[i]);
      passo = g.map((gi, i) => (taxa * gi) / (Math.sqrt(v[i]) + 1e-8));
    } else {
      m = m.map((mi, i) => 0.9 * mi + 0.1 * g[i]);
      v = v.map((vi, i) => 0.999 * vi + 0.001 * g[i] * g[i]);
      passo = m.map((mi, i) => {
        const mh = mi / (1 - 0.9 ** t), vh = v[i] / (1 - 0.999 ** t);
        return (taxa * mh) / (Math.sqrt(vh) + 1e-8);
      });
    }
    x -= passo[0];
    y -= passo[1];
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 1e3 || Math.abs(y) > 1e3) {
      pts.push([x, y]);
      return { pts, diverge: true };
    }
    pts.push([x, y]);
  }
  return { pts, diverge: false };
}

function widgetTrajetorias(model, el) {
  let chave = model.get("funcao") ?? "ravina";
  let taxa = model.get("taxa") ?? FUNCOES[chave].taxa;
  let passos = model.get("passos") ?? 100;
  let ruido = 0;
  const ativos = new Set(model.get("otimizadores") ?? OTIMIZADORES.map((o) => o.id));
  let fundo = null;
  const [raiz, parar] = criarRaiz(model, el, () => { fundo = null; desenhar(); });

  const TAXAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.9, 1.1];
  const faixaTaxa = h("span");
  const montarFaixaTaxa = () =>
    faixaTaxa.replaceChildren(faixaDeValores("taxa de aprendizado η", TAXAS, taxa, fmtTaxa, (v) => { taxa = v; desenhar(); }));
  montarFaixaTaxa();

  raiz.append(
    h("div", { class: "controles" },
      grupoBotoes(Object.entries(FUNCOES).map(([k, f]) => [k, f.nome]), chave, (v) => {
        chave = v;
        taxa = FUNCOES[v].taxa;
        fundo = null;
        montarFaixaTaxa();
        desenhar();
      }),
      faixaTaxa,
      faixaDeValores("passos", [20, 50, 100, 200, 500], passos, String, (v) => { passos = v; desenhar(); }),
      faixaDeValores("ruído", [0, 0.5, 1, 2], ruido, (v) => (v ? num(v, 1) : "sem"), (v) => { ruido = v; desenhar(); })
    ),
    h("div", { class: "controles" },
      ...OTIMIZADORES.map((o, i) =>
        caixa(o.nome, ativos.has(o.id), CORES[i], (marcada) => {
          if (marcada) ativos.add(o.id); else ativos.delete(o.id);
          desenhar();
        })
      )
    )
  );

  const W = 680, H = 340, M = { t: 8, r: 8, b: 30, l: 40 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const info = h("div", { class: "info" });
  const nota = h("div", { class: "nota" });
  raiz.append(svg, info, nota);

  // Fundo: níveis de log f em faixas, entre a cor da superfície e a cor neutra.
  function imagemFundo(fn) {
    const estilo = getComputedStyle(raiz);
    const c0 = rgb(estilo.getPropertyValue("--superficie") || "#fff");
    const c1 = rgb(estilo.getPropertyValue("--neutro") || "#b3b3b3");
    const nx = 170, ny = 76;
    const canvas = document.createElement("canvas");
    canvas.width = nx;
    canvas.height = ny;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(nx, ny);
    const valores = [];
    for (let j = 0; j < ny; j++)
      for (let i = 0; i < nx; i++) {
        const x = fn.x[0] + ((i + 0.5) / nx) * (fn.x[1] - fn.x[0]);
        const y = fn.y[1] - ((j + 0.5) / ny) * (fn.y[1] - fn.y[0]);
        valores.push(Math.log10(fn.f(x, y) + 1e-3));
      }
    const lo = Math.min(...valores), hi = Math.max(...valores);
    valores.forEach((v, k) => {
      const faixa = Math.floor(((v - lo) / (hi - lo)) * 12) / 12;
      const a = 0.05 + 0.75 * faixa;
      for (let c = 0; c < 3; c++) img.data[4 * k + c] = Math.round(c0[c] * (1 - a) + c1[c] * a);
      img.data[4 * k + 3] = 255;
    });
    ctx.putImageData(img, 0, 0);
    return canvas.toDataURL();
  }

  function desenhar() {
    const fn = FUNCOES[chave];
    const X = (x) => M.l + ((x - fn.x[0]) / (fn.x[1] - fn.x[0])) * (W - M.l - M.r);
    const Y = (y) => H - M.b - ((y - fn.y[0]) / (fn.y[1] - fn.y[0])) * (H - M.t - M.b);
    if (!fundo) fundo = imagemFundo(fn);
    svg.replaceChildren();
    svg.append(s("image", { href: fundo, x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, preserveAspectRatio: "none" }));
    const clip = s("clipPath", { id: "otm-clip" });
    clip.append(s("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b }));
    svg.append(clip);

    // Eixos
    for (const [a, b] of [fn.x]) {
      for (let v = Math.ceil(a); v <= b; v++)
        svg.append(s("text", { x: X(v), y: H - M.b + 14, "text-anchor": "middle", texto: String(v).replace("-", "−") }));
    }
    for (let v = Math.ceil(fn.y[0]); v <= fn.y[1]; v++)
      svg.append(s("text", { x: M.l - 6, y: Y(v) + 4, "text-anchor": "end", texto: String(v).replace("-", "−") }));
    svg.append(s("text", { x: (M.l + W - M.r) / 2, y: H - 2, "text-anchor": "middle", texto: "w₁" }));
    svg.append(s("text", { x: 10, y: (M.t + H - M.b) / 2, "text-anchor": "middle", texto: "w₂" }));

    // Mínimo e ponto inicial
    svg.append(s("path", {
      d: `M${X(fn.minimo[0]) - 6},${Y(fn.minimo[1])}h12M${X(fn.minimo[0])},${Y(fn.minimo[1]) - 6}v12`,
      stroke: "var(--texto)", "stroke-width": 2,
    }));
    svg.append(s("circle", { cx: X(fn.inicio[0]), cy: Y(fn.inicio[1]), r: 4, fill: "var(--texto)" }));

    const linhas = [];
    OTIMIZADORES.forEach((o, i) => {
      if (!ativos.has(o.id)) return;
      const { pts, diverge } = trajetoria(fn, o.id, taxa, passos, ruido);
      const caminho = pts.map(([x, y], k) => `${k ? "L" : "M"}${X(Math.max(-1e4, Math.min(1e4, x))).toFixed(1)},${Y(Math.max(-1e4, Math.min(1e4, y))).toFixed(1)}`).join("");
      svg.append(s("path", { d: caminho, fill: "none", stroke: CORES[i], "stroke-width": 2, "clip-path": "url(#otm-clip)", "stroke-linejoin": "round" }));
      const [xf, yf] = pts[pts.length - 1];
      if (!diverge) svg.append(s("circle", { cx: X(xf), cy: Y(yf), r: 3.5, fill: CORES[i], "clip-path": "url(#otm-clip)" }));
      const dist = Math.hypot(xf - fn.minimo[0], yf - fn.minimo[1]);
      linhas.push(diverge ? `${o.nome.split(" ")[0]}: diverge` : `${o.nome.split(" ")[0]}: f = ${valorF(fn.f(xf, yf))}, distância ao mínimo ${num(dist, 2)}`);
    });
    svg.setAttribute("aria-label", `Trajetórias dos otimizadores na função ${fn.nome}, com taxa de aprendizado ${taxa} e ${passos} passos`);
    info.textContent = linhas.length ? `Depois de ${passos} passos. ` + linhas.join(" · ") : "Marque um otimizador.";
    nota.textContent = chave === "ravina"
      ? "Na ravina, a curvatura na direção w₂ é 20 vezes maior do que na direção w₁. O SGD desce depressa em w₂ e anda devagar em w₁; com η perto de 1, ele passa a oscilar em w₂. O ponto preto é o início; a cruz é o mínimo."
      : "A função de Rosenbrock tem um vale curvo e estreito. O mínimo está em (1, 1). O ponto preto é o início.";
  }
  desenhar();
  return parar;
}

// ------------------------------------------------------------------ widget: Newton–Schulz

// Autovalores de uma matriz simétrica pequena (método de Jacobi).
function autovalores(A) {
  const n = A.length;
  const a = A.map((l) => l.slice());
  for (let varredura = 0; varredura < 60; varredura++) {
    let fora = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) fora += a[p][q] ** 2;
    if (fora < 1e-20) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-15) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), sn = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - sn * akq;
          a[k][q] = sn * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - sn * aqk;
          a[q][k] = sn * apk + c * aqk;
        }
      }
  }
  return a.map((l, i) => l[i]);
}

const mult = (A, B) => A.map((l) => B[0].map((_, j) => l.reduce((acc, v, k) => acc + v * B[k][j], 0)));
const transp = (A) => A[0].map((_, j) => A.map((l) => l[j]));
const somaM = (A, B, a = 1, b = 1) => A.map((l, i) => l.map((v, j) => a * v + b * B[i][j]));

function valoresSingulares(X) {
  return autovalores(mult(X, transp(X))).map((v) => Math.sqrt(Math.max(v, 0))).sort((p, q) => q - p);
}

// Matriz parecida com um gradiente: poucas direções fortes e muitas fracas.
function matrizGradiente(semente, linhas = 8, colunas = 16) {
  const aleatorio = gerador(semente);
  const G = Array.from({ length: linhas }, () => Array.from({ length: colunas }, () => 0));
  for (let r = 0; r < linhas; r++) {
    const peso = Math.exp(-0.45 * r);
    const u = Array.from({ length: linhas }, aleatorio), v = Array.from({ length: colunas }, aleatorio);
    for (let i = 0; i < linhas; i++) for (let j = 0; j < colunas; j++) G[i][j] += peso * u[i] * v[j];
  }
  return G;
}

const COEFICIENTES = {
  quintica: { nome: "Quíntica do Muon", abc: [3.4445, -4.775, 2.0315] },
  cubica: { nome: "Cúbica clássica", abc: [1.5, -0.5, 0] },
};

function iteracoesNS(G, [a, b, c], k) {
  const norma = Math.sqrt(G.flat().reduce((acc, v) => acc + v * v, 0)) + 1e-7;
  let X = G.map((l) => l.map((v) => v / norma));
  const historico = [valoresSingulares(X)];
  for (let t = 0; t < k; t++) {
    const A = mult(X, transp(X));
    const B = somaM(A, mult(A, A), b, c);
    X = somaM(X, mult(B, X), a, 1);
    historico.push(valoresSingulares(X));
  }
  return historico;
}

function widgetNewtonSchulz(model, el) {
  const [raiz, parar] = criarRaiz(model, el);
  let semente = 3;
  let coef = model.get("coeficientes") ?? "quintica";
  let k = model.get("iteracoes") ?? 5;
  const MAX = 10;

  raiz.append(h("div", { class: "controles" },
    grupoBotoes(Object.entries(COEFICIENTES).map(([c, v]) => [c, v.nome]), coef, (v) => { coef = v; desenhar(); }),
    faixaDeValores("iterações", Array.from({ length: MAX + 1 }, (_, i) => i), k, String, (v) => { k = v; desenhar(); }),
    h("button", { type: "button", class: "solto", texto: "Nova matriz", onclick: () => { semente += 1; desenhar(); } })
  ));

  const W = 680, H = 260, M = { t: 14, r: 16, b: 34, l: 46 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const info = h("div", { class: "info" });
  const nota = h("div", { class: "nota" });
  raiz.append(svg, info, nota);

  function desenhar() {
    const historico = iteracoesNS(matrizGradiente(semente), COEFICIENTES[coef].abc, MAX);
    const ymax = 1.3;
    const X = (t) => M.l + (t / MAX) * (W - M.l - M.r);
    const Y = (v) => H - M.b - (Math.min(v, ymax) / ymax) * (H - M.t - M.b);
    svg.replaceChildren();
    for (let v = 0; v <= ymax + 1e-9; v += 0.25) {
      svg.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), stroke: "var(--grade)" }));
      svg.append(s("text", { x: M.l - 6, y: Y(v) + 4, "text-anchor": "end", texto: num(v, 2) }));
    }
    for (let t = 0; t <= MAX; t++) svg.append(s("text", { x: X(t), y: H - M.b + 14, "text-anchor": "middle", texto: String(t) }));
    svg.append(s("text", { x: (M.l + W - M.r) / 2, y: H - 2, "text-anchor": "middle", texto: "Iteração de Newton–Schulz" }));
    svg.append(s("text", { x: 12, y: (M.t + H - M.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(M.t + H - M.b) / 2})`, texto: "Valor singular" }));
    svg.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(1), y2: Y(1), stroke: "var(--texto-2)", "stroke-dasharray": "4 3" }));
    svg.append(s("rect", { x: X(k) - 10, y: M.t, width: 20, height: H - M.t - M.b, fill: "var(--superficie-2)" }));
    const n = historico[0].length;
    for (let i = 0; i < n; i++) {
      const d = historico.map((sv, t) => `${t ? "L" : "M"}${X(t).toFixed(1)},${Y(sv[i]).toFixed(1)}`).join("");
      svg.append(s("path", { d, fill: "none", stroke: "var(--serie-1)", "stroke-width": 1.6, opacity: 0.8 }));
    }
    for (const v of historico[k]) svg.append(s("circle", { cx: X(k), cy: Y(v), r: 3.5, fill: "var(--serie-2)" }));
    const atual = historico[k];
    svg.setAttribute("aria-label", `Valores singulares durante ${k} iterações de Newton–Schulz`);
    info.textContent = `Iteração ${k}: valores singulares entre ${num(Math.min(...atual), 3)} e ${num(Math.max(...atual), 3)} ` +
      `(no início: entre ${num(Math.min(...historico[0]), 3)} e ${num(Math.max(...historico[0]), 3)}).`;
    nota.textContent = coef === "quintica"
      ? "A quíntica do Muon aumenta depressa os valores singulares pequenos. Depois de 5 iterações (o padrão do Muon), quase todos ficam entre 0,7 e 1,2, mas não exatamente em 1: o Muon troca precisão por velocidade."
      : "A cúbica clássica converge para exatamente 1, mas os valores singulares pequenos crescem devagar: com poucas iterações, as direções fracas do gradiente continuam fracas.";
  }
  desenhar();
  return parar;
}

// ------------------------------------------------------------------ widget: schedules

const SCHEDULES = [
  { id: "constante", nome: "Constante" },
  { id: "step", nome: "Step" },
  { id: "cosseno", nome: "Cosseno" },
  { id: "warmup-cosseno", nome: "Warmup + cosseno" },
  { id: "wsd", nome: "WSD" },
  { id: "one-cycle", nome: "One-cycle" },
];

// Taxa de aprendizado relativa (fração de η_max) no passo t de um total T.
function taxaRelativa(id, t, T, aquecimento, decaimento) {
  const w = Math.round(aquecimento * T);
  const cosseno = (p) => 0.5 * (1 + Math.cos(Math.PI * Math.min(1, Math.max(0, p))));
  if (id === "constante") return 1;
  if (id === "step") return t < 0.5 * T ? 1 : t < 0.75 * T ? 0.1 : 0.01;
  if (id === "cosseno") return cosseno(t / T);
  if (id === "warmup-cosseno") return t < w ? (t + 1) / w : cosseno((t - w) / (T - w));
  if (id === "wsd") {
    const d = Math.round(decaimento * T);
    if (t < w) return (t + 1) / w;
    if (t < T - d) return 1;
    return (T - t) / d;
  }
  // one-cycle: sobe até η_max em 30% do treino e desce em cosseno até quase zero
  const pico = 0.3 * T;
  return t < pico ? 0.04 + 0.96 * (1 - cosseno(t / pico)) : 1e-4 + (1 - 1e-4) * cosseno((t - pico) / (T - pico));
}

function widgetSchedules(model, el) {
  const [raiz, parar] = criarRaiz(model, el);
  let atual = model.get("schedule") ?? "warmup-cosseno";
  let aquecimento = 0.05, decaimento = 0.2;
  const T = 1000;

  raiz.append(
    h("div", { class: "controles" },
      grupoBotoes(SCHEDULES.map((sc) => [sc.id, sc.nome]), atual, (v) => { atual = v; desenhar(); })),
    h("div", { class: "controles" },
      faixaDeValores("warmup", [0.01, 0.02, 0.05, 0.1, 0.2], aquecimento, (v) => `${Math.round(v * 100)}%`, (v) => { aquecimento = v; desenhar(); }),
      faixaDeValores("decaimento final (WSD)", [0.1, 0.2, 0.3, 0.5], decaimento, (v) => `${Math.round(v * 100)}%`, (v) => { decaimento = v; desenhar(); }))
  );
  const W = 680, H = 240, M = { t: 12, r: 16, b: 34, l: 52 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const nota = h("div", { class: "nota" });
  raiz.append(svg, nota);

  const NOTAS = {
    constante: "A mesma taxa do começo ao fim. É simples, mas a perda para de cair perto do fim, porque os passos continuam grandes.",
    step: "Step decay: a taxa cai 10 vezes em pontos fixos (aqui, em 50% e 75% do treino). Era o padrão para treinar ResNets.",
    cosseno: "A taxa desce como meio ciclo de um cosseno: devagar no começo e no fim, depressa no meio.",
    "warmup-cosseno": "Warmup + cosseno: a taxa sobe em linha reta durante o warmup e depois desce em cosseno. É o padrão atual para Transformers e para AdamW.",
    wsd: "Warmup-stable-decay (WSD): warmup, depois uma taxa constante e um decaimento curto no fim. Como a fase constante não depende do total de passos, o treino pode continuar a partir de qualquer ponto dela.",
    "one-cycle": "A taxa sobe até o máximo em cerca de 30% do treino e depois desce até quase zero.",
  };

  function desenhar() {
    const X = (t) => M.l + (t / T) * (W - M.l - M.r);
    const Y = (v) => H - M.b - v * (H - M.t - M.b);
    svg.replaceChildren();
    for (let v = 0; v <= 1.0001; v += 0.25) {
      svg.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), stroke: "var(--grade)" }));
      svg.append(s("text", { x: M.l - 6, y: Y(v) + 4, "text-anchor": "end", texto: `${num(v, 2)}·η` }));
    }
    for (let p = 0; p <= 100; p += 20) svg.append(s("text", { x: X((p / 100) * T), y: H - M.b + 14, "text-anchor": "middle", texto: `${p}%` }));
    svg.append(s("text", { x: (M.l + W - M.r) / 2, y: H - 2, "text-anchor": "middle", texto: "Fração do treino" }));
    const caminho = (id) => Array.from({ length: T + 1 }, (_, t) =>
      `${t ? "L" : "M"}${X(t).toFixed(1)},${Y(taxaRelativa(id, Math.min(t, T - 1), T, aquecimento, decaimento)).toFixed(1)}`).join("");
    for (const sc of SCHEDULES)
      if (sc.id !== atual) svg.append(s("path", { d: caminho(sc.id), fill: "none", stroke: "var(--neutro)", "stroke-width": 1 }));
    svg.append(s("path", { d: caminho(atual), fill: "none", stroke: "var(--serie-1)", "stroke-width": 2.5 }));
    svg.setAttribute("aria-label", `Taxa de aprendizado ao longo do treino com o schedule ${SCHEDULES.find((sc) => sc.id === atual).nome}`);
    nota.textContent = NOTAS[atual] + " As linhas cinzas são os outros schedules.";
  }
  desenhar();
  return parar;
}

export default {
  render({ model, el }) {
    const tipo = model.get("tipo");
    if (tipo === "trajetorias") return widgetTrajetorias(model, el);
    if (tipo === "newton-schulz") return widgetNewtonSchulz(model, el);
    if (tipo === "schedules") return widgetSchedules(model, el);
    el.textContent = `Widget desconhecido: ${tipo}`;
  },
};
