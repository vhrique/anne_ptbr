# CLAUDE.md — Project Guide for AI Assistants

## Project Overview

**Engenharia de Redes Neurais Artificiais** is a graduate-level course book (in Brazilian Portuguese) for the "Engenharia de Redes Neurais Artificiais" course at Pontifícia Universidade Católica do Paraná (PUCPR). It covers neural networks from fundamentals to advanced topics, published as both an interactive website and a PDF book using MyST (Markedly Structured Text) / Jupyter Book.

- **Live site**: https://vhrique.github.io/anne_ptbr/
- **Author**: Dr. Victor Henrique Alves Ribeiro
- **Language**: Brazilian Portuguese

---

## Repository Structure

```
anne_ptbr/
├── myst.yml                     # Main project config: TOC, PDF export, bibliography
├── CLAUDE.md                    # This file
├── README.md                    # Course overview and links
├── references.bib               # BibTeX bibliography
│
├── Content files (Markdown):
│   ├── 00a_Prefacio.md          # Preface (root/frontmatter)
│   ├── 00b_Introducao.md        # Introduction to Neural Networks
│   ├── 01_Fundamentos.md        # Chapter header: Fundamentals
│   ├── 02_Componentes.md        # Chapter header: Components
│   ├── 03_Treinamento.md        # Chapter header: Training Neural Networks
│   ├── 04_Paradigmas.md         # Chapter header: Advanced Learning Paradigms
│   ├── 05_Aspectos.md           # Chapter header: Practical Aspects
│   ├── 06_Topicos.md            # Chapter header: Special Topics
│   ├── 07_Conteudos.md          # Chapter header: Additional Content
│   ├── Generalizacao.md         # Training: overfitting, shortcut learning, grokking
│   ├── Otimizacao.md            # Training: optimizers (SGD, Momentum, Adam, AdamW, Muon)
│   ├── Learning_Rate_Schedules.md # Training: learning rate schedules (warmup, cosine, WSD)
│   ├── Normalizacao.md          # Training: normalization layers
│   ├── Regularizacao.md         # Training: model regularization (L1/L2, dropout, weight averaging)
│   ├── Regularizacao_Dados.md   # Training: data regularization (more data, augmentation, label smoothing)
│   └── Destilacao.md            # Paradigms: distillation and self-distillation (after self-supervised learning)
│
├── Content files (Jupyter Notebooks, in book order):
│   ├── Perceptron.ipynb                          # 1. Fundamentos
│   ├── Perceptron_Multicamadas.ipynb
│   ├── Aprendizagem_Supervisionada.ipynb         #    (supervised learning and loss functions)
│   ├── Backpropagation.ipynb
│   ├── Camadas_Lineares_Ativacao.ipynb           # 2. Componentes
│   ├── 03_Redes_Neurais_Convolucionais.ipynb
│   ├── 04a_Redes_Neurais_Recorrentes.ipynb
│   ├── 04b_Transformers.ipynb
│   ├── Receita_Treino_ANN.ipynb                  # 3. Treinamento
│   ├── 05a_Aprendizagem_de_Metricas.ipynb        # 4. Paradigmas Avançados
│   ├── 05c_Aprendizagem_Nao_Supervisionada.ipynb
│   ├── 05b_Aprendizagem_Auto_Supervisionado.ipynb
│   ├── Aprendizagem_Joint_Embedding.ipynb
│   ├── Aprendizagem_Multitarefas.ipynb
│   ├── Modelos_Multimodais.ipynb
│   ├── Transfer_Learning.ipynb                   # 5. Aspectos (transfer learning, fine-tuning, LoRA)
│   ├── Reducao_Modelos.ipynb
│   ├── Adaptacao_Dominio.ipynb
│   ├── 08a_Novas_Fronteiras.ipynb                # 6. Tópicos
│   ├── 08b_Topicos_Especiais.ipynb
│   ├── A01_Fundamentos_de_Pytorch.ipynb          # 7. Conteúdos Adicionais
│   └── A03_Visao_Computacional.ipynb
│
├── figures/                     # 130+ images referenced in notebooks (PNG, JPG, SVG)
├── data/                        # Dataset files used in examples
├── projetos/                    # Final project templates and datasets
│
└── .github/workflows/
    ├── deploy.yml               # Build and deploy HTML to GitHub Pages
    └── pdf.yml                  # Build and upload PDF artifact
```

---

## Key Configuration: `myst.yml`

This is the single most important file. It controls:

### TOC Structure
The book is organized as:
- `00a_Prefacio.md` — frontmatter preface (standalone, no children)
- `01_Fundamentos.md` (Chapter 1) + children notebooks
- `02_Componentes.md` (Chapter 2) + children notebooks
- `03_Treinamento.md` (Chapter 3) + children pages and notebooks
- `04_Paradigmas.md` (Chapter 4) + children notebooks
- `05_Aspectos.md` (Chapter 5) + children notebooks
- `06_Topicos.md` (Chapter 6) + children notebooks
- `07_Conteudos.md` (Chapter 7) + children notebooks

**Important**: Chapter header files (`01_Fundamentos.md` through `07_Conteudos.md`) use `file:` (not `title:`) at depth-0 in the TOC. This is required for correct LaTeX chapter numbering in the PDF — `title:`-only entries produce `\section{}` which puts everything in "chapter 0", causing `0.x.y` section numbers instead of `x.y`.

### PDF Export
```yaml
exports:
  - format: pdf
    template: plain_latex_book
    output: exports/book.pdf
```
Uses the `plain_latex_book` template from MyST/jtex. Produces a LaTeX-compiled PDF.

### HTML Site
```yaml
site:
  template: book-theme
```
The HTML site uses the `book-theme` template, deployed to GitHub Pages.

---

## Build System

The project uses **MyST** (via `jupyter-book` npm package). Notebooks are not executed at build time (`execute_notebooks: off` in the old config; MyST 1.x handles this via cell metadata).

### PDF Build (GitHub Actions)
`.github/workflows/pdf.yml` installs:
- Node.js + `jupyter-book` (npm)
- TeX Live with XeLaTeX (`texlive-latex-extra`, `texlive-fonts-recommended`, `texlive-fonts-extra`, `texlive-lang-portuguese`, `texlive-xetex`, `latexmk`)

Then runs: `jupyter-book build --pdf`

### HTML Build (GitHub Actions)
`.github/workflows/deploy.yml` builds the HTML site and deploys to GitHub Pages.

---

## Image Handling in PDF

Images in notebooks use MyST directives. For PDF compatibility, image widths should be specified as percentages (not pixels), because pixel values are not valid in LaTeX:

```markdown
:::{figure} figures/image.png
:width: 80%
:::
```

Avoid specifying widths in pixels (`px`) — they cause LaTeX compilation errors.

---

## Common Tasks

### Adding a new notebook to the book
1. Add the `.ipynb` file to the repo root
2. Add `- file: notebook_name.ipynb` under the appropriate chapter's `children:` in `myst.yml`

### Adding a new chapter
1. Create a minimal `XX_ChapterTitle.md` with just `# Chapter Title`
2. Add `- file: XX_ChapterTitle.md` at depth-0 in the TOC in `myst.yml`
3. Add the chapter's notebook files as `children:` under it

### Fixing PDF image issues
- Replace pixel widths with percentages in `{figure}` directives
- Use `figures/` directory for all images

### Adding references
- Add BibTeX entries to `references.bib`
- Cite in notebooks with `{cite}\`key\``

---

## Notebooks Structure

Each notebook follows a consistent pattern:
- H1 (`#`) — notebook/section title (becomes `\section{}` in PDF)
- H2 (`##`) — subsections within the topic (becomes `\subsection{}`)
- H3 (`###`) — deeper subsections
- Code cells — Python examples (PyTorch, NumPy, scikit-learn, matplotlib)
- `## Referências` — references section at the end

Notebooks use Portuguese throughout. Code comments and variable names may be in English.

---

## Novo formato de capítulo (Generalização, Normalização e Regularização)

Desde dezembro de 2026, as páginas `Generalizacao.md`, `Normalizacao.md`, `Regularizacao.md` e `Regularizacao_Dados.md` usam um formato novo, que será levado aos outros capítulos. As quatro nasceram de um só capítulo e, por isso, compartilham `notebooks/regularizacao/`, `data/resultados/regularizacao/`, `figures/regularizacao/`, `widgets/regularizacao.mjs` e os rótulos `reg-`:

Os capítulos `Otimizacao.md` e `Learning_Rate_Schedules.md` usam o mesmo formato e compartilham `notebooks/otimizacao/`, `data/resultados/otimizacao/`, `figures/otimizacao/`, `widgets/otimizacao.mjs` e os rótulos `otm-` (Otimização) e `lrs-` (Learning Rate Schedules).

O capítulo `Destilacao.md` usa o mesmo formato, com `notebooks/destilacao/`, `data/resultados/destilacao/`, `figures/destilacao/`, `widgets/destilacao.mjs` e os rótulos `dest-`. As curvas de treino reutilizam o tipo `curvas` de `widgets/regularizacao.mjs`.

- **Página do livro** (por exemplo, `Regularizacao.md`): texto, equações, widgets interativos e trechos de código. O código não é escrito na página: ele vem dos notebooks pequenos com `{embed} #rotulo`.
- **Notebooks pequenos** (`notebooks/<capitulo>/NN_nome.ipynb`): autocontidos, executáveis no Colab (baixam os dados com `torchvision`). As células embutidas têm um rótulo na primeira linha: `#| label: reg-nome` (rótulos únicos no projeto inteiro, com prefixo do capítulo). Cada seção da página tem um link "Abrir no Colab": `https://colab.research.google.com/github/vhrique/anne_ptbr/blob/main/<caminho>.ipynb`.
- **TOC**: os notebooks pequenos entram como `children` da página com `hidden: true` (para o `{embed}` funcionar sem aparecer no menu). O export do PDF em `myst.yml` tem um `toc:` próprio, igual ao do site mas **sem** os notebooks ocultos. Ao mudar o sumário, atualize os dois.
- **Widgets** (`widgets/<capitulo>.mjs` + `widgets/estilo.css`): módulos ESM no formato anywidget, usados com a diretiva `:::{anywidget} ./widgets/x.mjs` e `:css: ./widgets/estilo.css`, com as propriedades em JSON no corpo. Os widgets não aparecem no PDF: cada widget é seguido de uma `{figure}` com `:class: hidden` (oculta no site, visível no PDF).
- **Resultados reais** (`data/resultados/<capitulo>/*.json`) e figuras para o PDF (`figures/<capitulo>/*.png`): gerados pelos próprios notebooks quando a variável de ambiente `ANNE_REPO` aponta para a raiz do repositório. Os widgets leem os JSON de `raw.githubusercontent.com/vhrique/anne_ptbr/main/`.
- **Treino**: na GPU do autor (WSL Ubuntu + uv), executando os notebooks com `ANNE_REPO` definido e salvando as saídas nos notebooks.
- **Citações**: entradas em `references.bib`, citadas com `{cite:p}` ou `{cite:t}`. A lista de referências é gerada automaticamente.
