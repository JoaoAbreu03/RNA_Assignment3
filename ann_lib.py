"""ann_lib - biblioteca do Trabalho 3 de Redes Neuronais Artificiais (2026/27).

Classificação com redes feed-forward escritas em NumPy (conversão do ann_lib.m
do Trabalho 2, adaptado de regressão para classificação).

Convenções usadas em toda a biblioteca:
  X      : (n, d)  uma observação por linha
  y      : (n,)    classe de cada observação, inteiros 0..K-1
  Y      : (n, 1)  alvo 0/1 no problema binário; (n, K) one-hot no multiclasse
  layers : lista [d, n1, ..., saída]
  theta  : (p,)    todos os parâmetros: W1, b1, W2, b2, ... (Wk é (n_in, n_out))
  task   : "binary" (1 sigmoide) ou "multiclass" (K softmax)

O scikit-learn só é importado dentro de check_metrics_against_sklearn e de
check_logistic_against_sklearn, para comparar com o nosso código.
"""
import base64
import functools
import io
import os
import textwrap
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =====================================================================
#  CONSTANTES
# =====================================================================
SEED = 42
FRACS = (0.70, 0.15, 0.15)
N_REF = 10
WIDTH = 88          # largura máxima do texto escrito, em caracteres

ARCHS = ("A", "B", "C")
ARCH_NAMES = {"A": "A - Referência", "B": "B - Larga", "C": "C - Profunda"}
ALGS = ("gd", "bfgs", "adam")
ALG_NAMES = {"gd": "Mini-batch GD", "bfgs": "BFGS", "adam": "Adam"}
ALG_SHORT = {"gd": "GD", "bfgs": "BFGS", "adam": "Adam"}
ALG_COLORS = {"gd": "#0072B2", "bfgs": "#009E73", "adam": "#D55E00"}
CLASS_COLORS = ("#0072B2", "#E69F00", "#C0392B", "#009E73", "#CC79A7", "#56B4E9", "#8C564B", "#7F7F7F",
                "#BCBD22", "#332288")       # com mais classes as cores repetem-se

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAYS_IN_MONTH = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# ---------------------------------------------------------------------
#  Configuração de cada dataset. É a única parte que muda de um dataset para
#  outro: para usar um dataset novo basta escrever um dicionário como estes.
#
#  Obrigatórias:
#    name, file      : nome e ficheiro CSV
#    target          : coluna do alvo
#    classes         : {valor no ficheiro: nome da classe}, pela ordem 0..K-1
#    numeric, binary, categorical : colunas de cada tipo (pode faltar um tipo que não exista)
#  Opcionais:
#    sep        : separador do CSV (por omissão, vírgula)
#    units      : descrição e unidades de cada coluna
#    excluded   : colunas de qualquer tipo, analisadas mas que não podem ser entradas da rede
#    keep_duplicates : True para não remover linhas iguais (ex.: dataset só com categóricas)
#    transforms : {coluna: "log1p" | "slog" | "sqrt"} para as assimétricas
#    unknown    : texto que marca um valor em falta nas categóricas
#    special    : {numérica: (valor especial, significado, {coluna: valor que deve coincidir})}
#    date       : (coluna do dia, coluna do mês), para procurar datas impossíveis; os meses
#                 são 1 a 12 ou os textos indicados em "order"
#    order      : {categórica: ordem das categorias nos gráficos}
#    log_axis   : numéricas desenhadas em escala logarítmica
#    scatter    : numéricas do gráfico de dispersão
#    difference : (a, b, c) numéricas em que se verifica se a = b - c (redundância)
#    group      : coluna que identifica observações da mesma origem
#    leak       : coluna que quase determina o alvo (só para inspeção)
#    compare    : (coluna, valor) cuja percentagem se mostra em cada categoria
#    rule       : (coluna, valor) da regra de uma linha que prevê a classe rara
# ---------------------------------------------------------------------
BANK = {
    "name": "Bank", "file": "bank.csv", "sep": ";", "target": "y",
    "classes": {"no": "no", "yes": "yes"},
    "numeric": ["age", "balance", "day", "duration", "campaign", "pdays", "previous"],
    "binary": ["default", "housing", "loan"],
    "categorical": ["job", "marital", "education", "contact", "month", "poutcome"],
    "excluded": ["duration"],
    "transforms": {"balance": "slog", "campaign": "log1p", "pdays": "log1p",
                   "previous": "log1p", "duration": "log1p"},
    "unknown": "unknown",
    "special": {"pdays": (-1, "nunca contactado", {"poutcome": "unknown", "previous": 0})},
    "date": ("day", "month"),
    "order": {"month": MONTHS},
    "log_axis": ["balance", "duration", "pdays", "previous", "campaign"],
    "compare": ("housing", "yes"),
    "rule": ("poutcome", "success"),
    "units": {
        "age": "anos", "balance": "saldo médio anual (EUR)", "day": "dia do MÊS do último contacto; a UCI diz 'day of the week'",
        "duration": "s (só conhecida depois da chamada)", "campaign": "nº de contactos nesta campanha",
        "pdays": "dias desde a campanha anterior (-1 = nunca contactado)",
        "previous": "nº de contactos antes desta campanha", "job": "profissão", "marital": "estado civil",
        "education": "escolaridade", "default": "crédito em incumprimento", "housing": "crédito à habitação",
        "loan": "crédito pessoal", "contact": "tipo de contacto", "month": "mês do último contacto",
        "poutcome": "resultado da campanha anterior", "y": "subscreveu o depósito (alvo)"}}

# O CTG.csv é uma cópia do CTG.xls da UCI: as 21 variáveis, o CLASS e o NSP da folha
# 'Data' (AC, FM, ... por segundo) e o identificador da gravação (FileName) da 'Raw Data'.
CTG = {
    "name": "CTG", "file": "CTG.csv", "sep": ",", "target": "NSP",
    "classes": {1: "normal", 2: "suspeito", 3: "patológico"},
    "numeric": ["LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV", "MLTV",
                "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median",
                "Variance", "Tendency"],
    "binary": [], "categorical": [],
    "transforms": {v: "sqrt" for v in ("AC", "FM", "DL", "DS", "DP", "MSTV", "ALTV", "MLTV",
                                       "Nzeros", "Variance")},
    "scatter": ["ASTV", "ALTV", "AC", "DP", "Mean"],
    "difference": ("Width", "Max", "Min"),
    "group": "FileName", "leak": "CLASS",
    "units": {
        "LB": "linha de base da FHR (bpm)", "AC": "acelerações por segundo",
        "FM": "movimentos fetais por segundo", "UC": "contrações uterinas por segundo",
        "DL": "desacelerações ligeiras por segundo", "DS": "desacelerações severas por segundo",
        "DP": "desacelerações prolongadas por segundo",
        "ASTV": "% do tempo com variabilidade de curto prazo anormal",
        "MSTV": "média da variabilidade de curto prazo",
        "ALTV": "% do tempo com variabilidade de longo prazo anormal",
        "MLTV": "média da variabilidade de longo prazo", "Width": "largura do histograma da FHR",
        "Min": "mínimo do histograma", "Max": "máximo do histograma", "Nmax": "nº de picos do histograma",
        "Nzeros": "nº de zeros do histograma", "Mode": "moda do histograma", "Mean": "média do histograma",
        "Median": "mediana do histograma", "Variance": "variância do histograma",
        "Tendency": "tendência do histograma (-1, 0, 1)", "NSP": "estado fetal (alvo)"}}

DEFAULT_OPTS = {
    "budget": 500, "lr": 0.01, "batch": 32, "seed": 42,
    "beta1": 0.9, "beta2": 0.999, "eps": 1e-8,                     # Adam
    "c1": 1e-4, "max_ls": 20, "grad_tol": 1e-6, "max_iter": np.inf}  # BFGS


# =====================================================================
#  ESCRITA DE RESULTADOS (mesmo formato em todo o notebook)
# =====================================================================
def print_title(name, text):
    """Título de um bloco de resultados: DATASET | assunto, com uma linha por baixo."""
    print(f"{name.upper()} | {text}")
    print("═" * WIDTH)


def print_note(text, indent=0):
    """Escreve um texto partido em linhas que cabem em WIDTH."""
    print(textwrap.fill(text, WIDTH, initial_indent=" " * indent, subsequent_indent=" " * indent,
                        break_on_hyphens=False))


def print_items(items, title=None):
    """Lista de pares (nome, valor) alinhada; os valores compridos continuam na linha de baixo."""
    if title:
        print(f"• {title}")
    items = [(str(k), str(v)) for k, v in items]
    if not items:
        print("  (nada a mostrar)\n")
        return
    w = max(len(k) for k, _ in items) + 2
    for k, v in items:
        lines = textwrap.wrap(v, WIDTH - w - 2, break_on_hyphens=False) or [""]
        print("  " + k.ljust(w) + lines[0])
        for line in lines[1:]:
            print(" " * (w + 2) + line)
    print()


def format_cell(v, decimals):
    """Texto de uma célula: sim/não, inteiros sem casas decimais, NaN como '-'."""
    if isinstance(v, (bool, np.bool_)):
        return "sim" if v else "não"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "-"
        return decimals.format(v) if isinstance(decimals, str) else f"{v:.{decimals}f}"
    return str(v)


def print_table(rows, title=None, decimals=3, keys=1, group=False, note=None):
    """Escreve uma tabela que nunca é mais larga do que WIDTH.

    rows     : lista de dicionários ou DataFrame (o índice não é mostrado)
    decimals : casas decimais, formato (ex.: "{:.1e}") ou {coluna: um dos dois}
    keys     : nº de colunas iniciais que identificam a linha; se a tabela não
               couber, continua por baixo e estas colunas são repetidas
    group    : True separa as linhas sempre que muda o valor da primeira coluna
    """
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if title:
        print(f"• {title}")
    if df.empty:
        print("  (nada a mostrar)\n")
        return
    dec = decimals if isinstance(decimals, dict) else {c: decimals for c in df.columns}
    cols = []
    for j, c in enumerate(df.columns):
        raw = df.iloc[:, j].tolist()
        cells = [format_cell(v, dec.get(c, 3)) for v in raw]
        left = j < keys and any(isinstance(v, str) for v in raw)
        if group and j == 0:
            cells = [v if i == 0 or v != cells[i - 1] else "" for i, v in enumerate(cells)]
        w = max([9] + [len(v) for v in cells] + [len(p) for p in str(c).split()])
        head = textwrap.wrap(str(c), w, break_on_hyphens=False)
        w = max(len(v) for v in cells + head)
        cols.append((head, cells, w, left))
    blocks, used = [[]], sum(c[2] + 2 for c in cols[:keys])
    start = used
    for c in cols[keys:]:
        if blocks[-1] and used + c[2] > WIDTH:
            blocks.append([])
            used = start
        blocks[-1].append(c)
        used += c[2] + 2
    first = df.iloc[:, 0].tolist()
    for block in blocks:
        part = cols[:keys] + block
        h = max(len(c[0]) for c in part)
        for i in range(h):
            print("  ".join(([""] * (h - len(c[0])) + c[0])[i].ljust(c[2]) if c[3] else
                            ([""] * (h - len(c[0])) + c[0])[i].rjust(c[2]) for c in part).rstrip())
        print("─" * (sum(c[2] + 2 for c in part) - 2))
        for i in range(len(df)):
            if group and i and first[i] != first[i - 1]:
                print()
            print("  ".join(c[1][i].ljust(c[2]) if c[3] else c[1][i].rjust(c[2]) for c in part).rstrip())
        print()
    if note:
        print_note(note)
        print()


def format_percent(n, total):
    """'n (p%)' com uma casa decimal."""
    return f"{n} ({100 * n / total:.1f}%)"


# =====================================================================
#  CONFIGURAÇÃO DO ESTUDO
# =====================================================================
def get_config():
    """Definições do estudo: 5 folds na afinação e 30 runs por combinação, como pede o enunciado."""
    return {"budget": 500, "k_folds": 5, "seeds": list(range(1, 31)),
            "lr_grid": {"gd": 10.0 ** np.arange(-3, 0, 0.5), "adam": 10.0 ** np.arange(-4, -1, 0.5)},
            "max_grid_ext": 2, "n_jobs": max(1, (os.cpu_count() or 2) - 2), "fig_dir": "figuras"}


def print_config(cfg):
    """Mostra as definições do estudo e as definições fixas dos algoritmos."""
    o = DEFAULT_OPTS
    print_title("Configuração", "definições do estudo")
    print_items([
        ("Orçamento", f"{cfg['budget']} equivalentes de época por treino"),
        ("Afinação", f"validação cruzada com {cfg['k_folds']} folds"),
        ("Experiências finais", f"seeds {cfg['seeds'][0]} a {cfg['seeds'][-1]}"),
        ("Processos em paralelo", cfg["n_jobs"])], "Estudo")
    print_items([
        ("Rede", "tanh nas camadas escondidas, pesos Glorot normal, bias = 0, sem regularização"),
        ("Mini-batch GD", f"B = {o['batch']}"),
        ("Adam", f"B = {o['batch']}, beta1 = {o['beta1']}, beta2 = {o['beta2']}, eps = {o['eps']:.0e}"),
        ("BFGS", f"line search de backtracking (Armijo, c1 = {o['c1']:.0e}, passo inicial 1, divide por 2, "
                 f"máx. {o['max_ls']} tentativas)"),
        ("Paragem do BFGS", f"||g|| < {o['grad_tol']:.0e}, fim do orçamento ou line search falhada também "
                            f"na direção -g; sem outro limite de iterações")], "Redes e algoritmos")


# =====================================================================
#  PASSO 1 - LEITURA E INSPEÇÃO
# =====================================================================
def check_config(config, columns):
    """Confirma que a configuração tem o necessário e que as colunas indicadas existem no ficheiro."""
    variables = [c for k in ("numeric", "binary", "categorical") for c in config.get(k, [])]
    used = variables + [config["target"]] + [config[k] for k in ("group", "leak") if config.get(k)]
    missing = [c for c in used if c not in columns]
    if not variables:
        raise ValueError(f"{config['name']}: faltam as variáveis (numeric, binary ou categorical)")
    if missing:
        raise ValueError(f"{config['name']}: colunas que não existem no ficheiro: {missing} (confirmar também 'sep')")
    if len(set(variables)) < len(variables) or config["target"] in variables:
        raise ValueError(f"{config['name']}: há variáveis repetidas ou o alvo está nas variáveis")
    unknown = [c for c in config.get("excluded", []) if c not in variables]
    if unknown:
        raise ValueError(f"{config['name']}: 'excluded' tem colunas que não estão nas variáveis: {unknown}")


def load_dataset(config):
    """Lê o CSV descrito em config e devolve o dicionário do dataset.

    Serve para qualquer dataset de classificação com um dicionário como BANK ou
    CTG. As linhas sem alvo (vazias ou de totais) são removidas. O tipo de saída
    da rede sai do número de classes: 2 -> "binary", mais -> "multiclass".
    """
    data = pd.read_csv(config["file"], sep=config.get("sep", ","), float_precision="round_trip")
    check_config(config, data.columns)
    df = data[data[config["target"]].notna()].reset_index(drop=True)
    y = df[config["target"]].map({v: k for k, v in enumerate(config["classes"])})
    if y.isna().any():
        raise ValueError(f"{config['name']}: o alvo tem valores que não estão em 'classes'")
    D = {"numeric": [], "binary": [], "categorical": [], "keep_duplicates": False, "excluded": [],
         "transforms": {}, "unknown": None, "special": {}, "date": None, "order": {}, "log_axis": [], "scatter": [],
         "difference": None, "group": None, "leak": None, "compare": None, "rule": None}
    D.update(config)
    group = D["group"]
    D.update(df=df, y=y.to_numpy().astype(int), classes=list(config["classes"].values()),
             task="binary" if len(config["classes"]) == 2 else "multiclass",
             inputs={k: [v for v in D[k] if v not in D["excluded"]] for k in ("numeric", "binary", "categorical")},
             units={c: config.get("units", {}).get(c, "sem descrição")
                    for c in D["numeric"] + D["binary"] + D["categorical"]},
             groups=None if group is None else df[group].astype(str).to_numpy(),
             n_removed_empty=len(data) - len(df))
    return D


def describe_dataset(D):
    """Mostra variáveis, tipos, unidades, estatísticas e distribuição das classes."""
    df, n = D["df"], len(D["df"])
    print_title(D["name"], "leitura e inspeção")
    print_items([("Observações", n), ("Variáveis", len(D["numeric"] + D["binary"] + D["categorical"])),
                 ("Linhas removidas do ficheiro", f"{D['n_removed_empty']} (vazias ou de totais)")])
    print_table([{"classe": c, "observações": int(np.sum(D["y"] == k)), "%": 100 * np.mean(D["y"] == k)}
                 for k, c in enumerate(D["classes"])], f"Alvo: {D['target']}", decimals=1)
    cols = D["numeric"]
    if cols:
        print_items([(c, D["units"][c]) for c in cols], "Variáveis numéricas: significado e unidades")
        print_table(pd.DataFrame({"variável": cols, "min": df[cols].min(), "Q1": df[cols].quantile(0.25),
                                  "mediana": df[cols].median(), "média": df[cols].mean(),
                                  "Q3": df[cols].quantile(0.75), "max": df[cols].max(), "desvio": df[cols].std(),
                                  "assimetria": df[cols].skew(), "NaN": df[cols].isna().sum()}).round(4),
                    "Variáveis numéricas: estatísticas",
                    decimals={**dict.fromkeys(["min", "Q1", "mediana", "média", "Q3", "max", "desvio"], "{:.5g}"),
                              "assimetria": 2})
    cat = D["binary"] + D["categorical"]
    if cat:
        print_items([(c, f"{D['units'][c]}: " + ", ".join(f"{k}\u00a0{v}" for k, v in df[c].value_counts().items()))
                     for c in cat], "Variáveis categóricas: significado e contagens")


def check_data_quality(D):
    """Procura valores em falta escondidos, duplicados e valores incoerentes.

    As verificações específicas (valor especial, datas, grupos, coluna que quase
    determina o alvo) só aparecem se a configuração do dataset as indicar.
    """
    df, target, n = D["df"], D["target"], len(D["df"])
    cols = D["numeric"] + D["binary"] + D["categorical"]
    dup = df.duplicated(subset=cols + [target])
    items = [("Valores NaN", int(df[cols + [target]].isna().sum().sum())),
             ("Linhas duplicadas (variáveis + alvo)", int(dup.sum())),
             ("Mesmas variáveis, alvo diferente", int(df.duplicated(subset=cols).sum() - dup.sum()))]
    if D["date"] is not None:
        day, month = D["date"]
        days = df[month].map(dict(zip(D["order"].get(month, range(1, 13)), DAYS_IN_MONTH)))
        items += [(f"Valores de {day}", f"{df[day].min()} a {df[day].max()}"),
                  ("Datas impossíveis (ex.: 31 de junho)", int((df[day] > days).sum()))]
    if D["difference"] is not None:
        a, b, c = D["difference"]
        items.append((f"{a} = {b} - {c}", f"em {100 * (df[a] == df[b] - df[c]).mean():.0f}% das linhas"))
    print_title(D["name"], "qualidade dos dados")
    print_items(items, "Verificações gerais")
    if D["unknown"] is not None:
        nu = {c: int((df[c] == D["unknown"]).sum()) for c in D["binary"] + D["categorical"]}
        print_table([{"variável": c, "observações": v, "%": 100 * v / n} for c, v in nu.items() if v],
                    f"Valores em falta escritos como '{D['unknown']}'", decimals=1)
    for c, (value, meaning, same) in D["special"].items():
        sel = df[c] == value
        print_items([("Observações", format_percent(int(sel.sum()), n))]
                    + [(f"Coincide com {c2} = {v2}", "em todas as linhas" if (sel == (df[c2] == v2)).all() else "não")
                       for c2, v2 in same.items()], f"Valor especial: {c} = {value} ({meaning})")
    if D["groups"] is not None:
        g = pd.Series(D["y"]).groupby(D["groups"])
        size = g.size()
        print_items([("Grupos", len(size)),
                     ("Com mais de uma observação", f"{int((size > 1).sum())} (máx. {size.max()})"),
                     ("Com mais de uma classe", int((g.nunique() > 1).sum()))],
                    f"Observações da mesma origem ({D['group']})")
    if D["leak"] is not None:
        t = pd.crosstab(df[target].convert_dtypes(), df[D["leak"]].convert_dtypes())
        t.insert(0, f"{target} \\ {D['leak']}", [str(v) for v in t.index])
        print_table(t, f"{D['leak']} quase determina o alvo, por isso não é entrada (nº de observações)")
    out = [(c, len(compute_boxplot_stats(df[c].to_numpy(float))["out"])) for c in D["numeric"]]
    print_table([{"variável": c, "outliers": k, "%": 100 * k / n} for c, k in out if k],
                "Outliers pela regra 1.5*IQR (assinalados, não removidos)", decimals=1)


def clean_dataset(D):
    """Remove linhas com NaN e duplicados exatos (salvo D["keep_duplicates"]). Os outliers ficam."""
    df = D["df"]
    cols = D["numeric"] + D["binary"] + D["categorical"] + [D["target"]]
    valid = df[cols].notna().all(axis=1)
    dup = df.duplicated(subset=cols) & (not D["keep_duplicates"])
    keep = (valid & ~dup).to_numpy()
    out = dict(D)
    out["df"] = df[keep].reset_index(drop=True)
    out["y"] = D["y"][keep]
    out["groups"] = None if D["groups"] is None else D["groups"][keep]
    print_title(D["name"], "limpeza")
    print_items([("Linhas antes", len(df)), ("Removidas, com valores em falta", int((~valid).sum())),
                 ("Removidas, duplicadas", int((valid & dup).sum())), ("Linhas depois", int(keep.sum()))])
    return out


# =====================================================================
#  PASSO 2 - ANÁLISE EXPLORATÓRIA
# =====================================================================
def create_figure(*args, **kwargs):
    """plt.subplots com as cores claras de origem do matplotlib.

    O PyCharm com tema escuro muda as cores dos gráficos; assim as figuras saem
    iguais em qualquer editor.
    """
    plt.rcParams.update({k: v for k, v in plt.rcParamsDefault.items()
                         if "color" in k or k == "axes.prop_cycle"})
    return plt.subplots(*args, **kwargs)


def finish_figure(fig, name, fig_dir):
    """Grava a figura em fig_dir/name.png e mostra-a."""
    os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, name + ".png"), dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def make_grid(n, ncols, w=3.4, h=2.6):
    """Cria uma grelha de n eixos (os que sobram ficam escondidos)."""
    nrows = int(np.ceil(n / ncols))
    fig, axs = create_figure(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    axs = axs.ravel()
    for a in axs[n:]:
        a.axis("off")
    return fig, axs


def get_class_color(k):
    """Cor da classe k, para qualquer número de classes."""
    return CLASS_COLORS[k % len(CLASS_COLORS)]


def plot_target(D, fig_dir):
    """Gráfico de barras do alvo com a contagem de cada classe."""
    cnt = np.bincount(D["y"], minlength=len(D["classes"]))
    fig, ax = create_figure(figsize=(4.8, 3.4))
    ax.bar(D["classes"], cnt, color=[get_class_color(k) for k in range(len(cnt))])
    for i, c in enumerate(cnt):
        ax.text(i, c, f"{c} ({100 * c / cnt.sum():.1f}%)", ha="center", va="bottom")
    ax.set_ylim(0, cnt.max() * 1.12)
    ax.set_ylabel("observações")
    ax.set_title(f"{D['name']} - classes")
    finish_figure(fig, f"{D['name'].lower()}_alvo", fig_dir)


def plot_histograms(D, fig_dir):
    """Histograma de cada variável numérica."""
    fig, axs = make_grid(len(D["numeric"]), 4 if len(D["numeric"]) <= 12 else 6)
    for ax, c in zip(axs, D["numeric"]):
        ax.hist(D["df"][c], bins=40, color="#5B7FA6")
        ax.set_title(c)
    fig.suptitle(f"{D['name']} - histogramas")
    fig.tight_layout()
    finish_figure(fig, f"{D['name'].lower()}_histogramas", fig_dir)


def plot_by_class(D, fig_dir):
    """Box plots (desenhados por nós) de cada variável numérica por classe."""
    fig, axs = make_grid(len(D["numeric"]), 4 if len(D["numeric"]) <= 12 else 6)
    for ax, c in zip(axs, D["numeric"]):
        v = D["df"][c].to_numpy(float)
        for k in range(len(D["classes"])):
            draw_boxplot(ax, v[D["y"] == k], k, get_class_color(k))
        ax.set_xticks(range(len(D["classes"])), D["classes"], fontsize=8)
        if c in D["log_axis"]:
            ax.set_yscale("symlog")
        ax.set_title(c)
    fig.suptitle(f"{D['name']} - variáveis por classe")
    fig.tight_layout()
    finish_figure(fig, f"{D['name'].lower()}_por_classe", fig_dir)


def plot_correlation(D, fig_dir, thr=0.7):
    """Matriz de correlação das variáveis numéricas e lista dos pares com |r| >= thr."""
    names = D["numeric"]
    C = np.corrcoef(D["df"][names].dropna().to_numpy(float), rowvar=False)
    s = 0.42 * len(names) + 2.5
    fig, ax = create_figure(figsize=(s + 0.8, s))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{C[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(C[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f"{D['name']} - correlação")
    finish_figure(fig, f"{D['name'].lower()}_correlacao", fig_dir)
    pairs = [(abs(C[i, j]), names[i], names[j], C[i, j])
             for i in range(len(names)) for j in range(i + 1, len(names)) if abs(C[i, j]) >= thr]
    if pairs:
        print_table([{"par": f"{a} / {b}", "r": f"{r:+.2f}"} for _, a, b, r in sorted(pairs, reverse=True)],
                    f"Pares de variáveis com |r| >= {thr}")
    else:
        print_note(f"Nenhum par de variáveis tem |r| >= {thr}.")


def plot_categorical(D, fig_dir):
    """Contagens de cada variável categórica e percentagem de cada classe por categoria.

    Na percentagem não se desenha a classe 0 (é o que falta para 100%).
    """
    df, cats = D["df"], D["categorical"] + D["binary"]
    K = len(D["classes"])
    for kind in ("contagens", "taxa"):
        fig, axs = make_grid(len(cats), 3, 4.6, 3.1)
        for ax, c in zip(axs, cats):
            found = list(df[c].value_counts().index)
            order = [v for v in D["order"].get(c, []) if v in found]
            order += [v for v in found if v not in order]
            if kind == "contagens":
                ax.bar(order, [int((df[c] == k).sum()) for k in order], color="#5B7FA6")
                ax.set_ylabel("observações")
            else:
                w = 0.8 / (K - 1)
                for k in range(1, K):
                    x = np.arange(len(order)) + (k - K / 2) * w
                    ax.bar(x, [100 * np.mean(D["y"][(df[c] == v).to_numpy()] == k) for v in order], w,
                           color=get_class_color(k), label=D["classes"][k])
                    ax.axhline(100 * np.mean(D["y"] == k), color="k" if K == 2 else get_class_color(k), ls="--", lw=1)
                ax.set_xticks(range(len(order)), order)
                ax.set_ylabel(f"% {D['classes'][1]}" if K == 2 else "% da classe")
            ax.tick_params(axis="x", rotation=60 if len(order) > 4 else 0)
            ax.set_title(c)
        if kind == "taxa" and K > 2:
            axs[0].legend(fontsize=7)
        fig.suptitle(f"{D['name']} - " + ("contagens por categoria" if kind == "contagens"
                                          else "percentagem de cada classe por categoria (tracejado = média)"))
        fig.tight_layout()
        finish_figure(fig, f"{D['name'].lower()}_categoricas_{kind}", fig_dir)


def plot_scatter(D, fig_dir):
    """Pairplot das variáveis em D["scatter"], coloridas por classe."""
    names = D["scatter"]
    m = len(names)
    fig, axs = create_figure(m, m, figsize=(2.3 * m, 2.3 * m))
    X = D["df"][names].to_numpy(float)
    for i in range(m):
        for j in range(m):
            ax = axs[i, j]
            for k in range(len(D["classes"])):
                sel = D["y"] == k
                if i == j:
                    ax.hist(X[sel, i], bins=25, density=True, alpha=0.5, color=get_class_color(k))
                else:
                    ax.scatter(X[sel, j], X[sel, i], s=4, alpha=0.4, color=get_class_color(k),
                               label=D["classes"][k])
            if i == m - 1:
                ax.set_xlabel(names[j])
            if j == 0:
                ax.set_ylabel(names[i])
            ax.tick_params(labelsize=6)
    h, lab = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), markerscale=4, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"{D['name']} - variáveis relevantes por classe")
    finish_figure(fig, f"{D['name'].lower()}_dispersao", fig_dir)


def print_numeric_by_class(D):
    """Mediana, percentagem de positivos e correlação com o alvo de cada variável numérica."""
    df, y = D["df"], D["y"]
    g = [D["classes"][k] for k in y]
    med, pos = df[D["numeric"]].groupby(g).median(), 100 * (df[D["numeric"]] > 0).groupby(g).mean()
    t = pd.DataFrame({"variável": D["numeric"]}, index=D["numeric"])
    t["correlação com o alvo"] = df[D["numeric"]].corrwith(pd.Series(y))
    for c in D["classes"]:
        t[f"mediana {c}"] = med.loc[c]
    for c in D["classes"]:
        t[f"% > 0 {c}"] = pos.loc[c]
    print_table(t.loc[t["correlação com o alvo"].abs().sort_values(ascending=False).index],
                "Variáveis numéricas, da mais para a menos correlacionada com o alvo",
                decimals={"correlação com o alvo": 2, **{f"mediana {c}": "{:.4g}" for c in D["classes"]},
                          **{f"% > 0 {c}": 1 for c in D["classes"]}},
                note="% > 0 = percentagem de observações da classe com valor positivo.")


def print_class_tables(D):
    """Medidas de cada variável por classe.

    Numéricas: mediana e percentagem de valores positivos em cada classe, e
    correlação com o alvo (0..K-1). Categóricas: percentagem de cada classe por
    categoria, também só nas linhas com o valor especial, e a percentagem de
    D["compare"].
    """
    df, y, K = D["df"], D["y"], len(D["classes"])
    print_title(D["name"], "medidas por classe")
    if D["numeric"]:
        print_numeric_by_class(D)
    for c in D["categorical"] + D["binary"]:
        by = df[c]
        t = pd.DataFrame({"observações": by.value_counts()})
        for k in range(1, K):
            t[f"% {D['classes'][k]}"] = 100 * pd.Series(y == k).groupby(by).mean()
        for col, (value, _, _) in D["special"].items():
            sel = (df[col] == value).to_numpy()
            for k in range(1, K):
                t[f"% {D['classes'][k]} com {col} = {value}"] = 100 * pd.Series(y == k)[sel].groupby(by[sel]).mean()
        if D["compare"] is not None and D["compare"][0] != c:
            t[f"% {D['compare'][0]} = {D['compare'][1]}"] = \
                100 * (df[D["compare"][0]] == D["compare"][1]).groupby(by).mean()
        t.insert(0, c, t.index)
        print_table(t.sort_values(f"% {D['classes'][1]}"), f"{c} ({D['units'][c]})", decimals=1)


def run_eda(D, fig_dir):
    """Análise exploratória completa: as figuras dependem dos tipos de variáveis do dataset."""
    plot_target(D, fig_dir)
    if D["numeric"]:
        plot_histograms(D, fig_dir)
        plot_by_class(D, fig_dir)
    if len(D["numeric"]) > 1:
        plot_correlation(D, fig_dir)
    if D["categorical"] + D["binary"]:
        plot_categorical(D, fig_dir)
    if len(D["scatter"]) > 1:
        plot_scatter(D, fig_dir)
    print_class_tables(D)


# =====================================================================
#  PASSO 3 - PRÉ-PROCESSAMENTO (estatísticas só do treino)
# =====================================================================
def transform_column(v, kind):
    """Transformação de uma variável assimétrica.

    log1p : log(1 + max(v, 0)), para contagens; os valores negativos passam a 0
    slog  : sinal(v) * log(1 + |v|), para variáveis com valores negativos
    sqrt  : raiz quadrada, para taxas muito pequenas e com muitos zeros
    """
    v = np.asarray(v, float)
    if kind == "log1p":
        return np.log1p(np.maximum(v, 0))
    if kind == "slog":
        return np.sign(v) * np.log1p(np.abs(v))
    if kind == "sqrt":
        return np.sqrt(np.maximum(v, 0))
    return v


def transform_numeric(df, names, transforms):
    """Matriz (n, nº de numéricas) já transformada; sem numéricas tem 0 colunas."""
    return np.column_stack([np.empty((len(df), 0))] + [transform_column(df[c], transforms.get(c)) for c in names])


def fit_preprocessor(D, idx, extra=()):
    """Calcula médias, desvios e listas de categorias nas linhas idx (treino).

    extra: variáveis excluídas, de qualquer tipo, que desta vez também são entradas.
    """
    df = D["df"].iloc[idx]
    num, binary, cats = (D["inputs"][k] + [v for v in extra if v in D[k]] for k in ("numeric", "binary", "categorical"))
    S = {"num": num, "cats": {}, "bin": {c: sorted(df[c].unique())[-1] for c in binary},      # valor codificado com 1
         "transforms": D["transforms"]}
    Z = transform_numeric(df, S["num"], S["transforms"])
    S["mu"] = Z.mean(axis=0)
    sd = Z.std(axis=0, ddof=1)
    S["sd"] = np.where(sd > 0, sd, 1.0)
    for c in cats:
        S["cats"][c] = sorted(df[c].unique())
    S["names"] = (S["num"] + [f"{c}_{v}" for c, v in S["bin"].items()]
                  + [f"{c}_{k}" for c, ks in S["cats"].items() for k in ks])
    return S


def apply_preprocessor(D, idx, S):
    """Aplica o pré-processamento às linhas idx.

    Numéricas: transformação e z-score. Binárias: 0/1. Categóricas: one-hot; o
    texto de valor em falta conta como categoria e uma não vista no treino fica a zeros.
    """
    df = D["df"].iloc[idx]
    Z = transform_numeric(df, S["num"], S["transforms"])
    blocks = [(Z - S["mu"]) / S["sd"]]
    for c, v in S["bin"].items():
        blocks.append((df[c] == v).to_numpy(float)[:, None])
    for c, ks in S["cats"].items():
        blocks.append((df[c].to_numpy()[:, None] == np.array(ks, dtype=object)[None, :]).astype(float))
    return np.hstack(blocks)


def encode_target(y, task, K):
    """y (n,) -> Y: (n, 1) com 0/1 no binário, (n, K) one-hot no multiclasse."""
    if task == "binary":
        return y.astype(float)[:, None]
    return np.eye(K)[y]


def compute_class_weights(y, K):
    """Pesos w_c = n / (K * n_c), calculados com as classes do treino."""
    return len(y) / (K * np.bincount(y, minlength=K))


def build_data(D, parts, extra=()):
    """Pré-processa as partes {"tr": idx, "va": idx, "te": idx} com ajuste em "tr".

    Devolve X e Y de cada parte, os pesos das classes e a informação do dataset.
    """
    S = fit_preprocessor(D, parts["tr"], extra)
    K = len(D["classes"])
    P = {"name": D["name"], "task": D["task"], "K": K, "classes": D["classes"], "names": S["names"]}
    for p, idx in parts.items():
        P["X" + p] = apply_preprocessor(D, idx, S)
        P["y" + p] = D["y"][idx]
        P["Y" + p] = encode_target(D["y"][idx], D["task"], K)
    P["d"] = P["Xtr"].shape[1]
    P["class_w"] = compute_class_weights(P["ytr"], K)
    return P


def report_preprocessing(D, P, idx_train):
    """Mostra as entradas finais e o efeito das transformações na assimetria (treino)."""
    df = D["df"].iloc[idx_train]
    print_title(D["name"], "pré-processamento (ajustado só no treino)")
    print(f"• Entradas da rede: {P['d']}")
    print_note(", ".join(P["names"]), indent=2)
    print()
    rows = []
    for c in D["inputs"]["numeric"]:
        if c in D["transforms"]:
            v = df[c].to_numpy(float)
            rows.append({"variável": c, "transformação": D["transforms"][c], "assimetria antes": pd.Series(v).skew(),
                         "assimetria depois": pd.Series(transform_column(v, D["transforms"][c])).skew()})
    if rows:
        print_table(rows, "Transformações das variáveis assimétricas", decimals=2, keys=2)
    print_table([{"classe": c, "peso": w} for c, w in zip(P["classes"], P["class_w"])],
                "Pesos das classes (para o estudo do desequilíbrio)")


# =====================================================================
#  PASSO 4 - DIVISÃO DOS DADOS
# =====================================================================
def split_stratified(y, fracs=FRACS, seed=SEED):
    """Divisão aleatória estratificada em treino/validação/teste (por classe)."""
    rng = np.random.default_rng(seed)
    parts = {"tr": [], "va": [], "te": []}
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n1 = int(round(fracs[0] * len(idx)))
        n2 = n1 + int(round(fracs[1] * len(idx)))
        parts["tr"].append(idx[:n1])
        parts["va"].append(idx[n1:n2])
        parts["te"].append(idx[n2:])
    return {k: np.sort(np.concatenate(v)) for k, v in parts.items()}


def stratified_kfold(y, idx, k, seed=SEED):
    """k folds estratificados das linhas idx. Devolve [(treino, validação), ...]."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(idx), int)
    start = 0
    for c in np.unique(y[idx]):
        pos = rng.permutation(np.flatnonzero(y[idx] == c))
        fold[pos] = (np.arange(len(pos)) + start) % k
        start += len(pos)
    return [(idx[fold != f], idx[fold == f]) for f in range(k)]


def report_split(D, parts):
    """Contagens por classe em cada parte, erro-padrão do recall e fuga por grupo."""
    names = {"tr": "treino", "va": "validação", "te": "teste"}
    print_title(D["name"], f"divisão {'/'.join(f'{100 * f:.0f}' for f in FRACS)} estratificada (seed {SEED})")
    print_table([{"parte": names[p],
                  **dict(zip(D["classes"], np.bincount(D["y"][i], minlength=len(D["classes"])).tolist())),
                  "total": len(i)} for p, i in parts.items()], "Observações por classe")
    print_table([{"classe": c, "erro-padrão": np.sqrt(0.21 / np.sum(D["y"][parts["te"]] == k))}
                 for k, c in enumerate(D["classes"])],
                "Erro-padrão do recall no teste, só pelo nº de observações (para recall = 0.7)")
    if D["groups"] is not None:
        g = D["groups"]
        leak = np.isin(g[parts["te"]], np.concatenate([g[parts["tr"]], g[parts["va"]]]))
        print_note(f"{int(leak.sum())} de {len(leak)} observações de teste "
                   f"({100 * leak.mean():.0f}%) têm o mesmo {D['group']} que observações de treino ou validação.")
        print()


# =====================================================================
#  PASSO 5 - REDE
# =====================================================================
def get_layers(arch, d, K, N=N_REF):
    """Camadas das arquiteturas do enunciado (K = 1 no problema binário)."""
    hidden = {"A": [N], "B": [10 * N], "C": [N] * 10}[arch]
    return [d] + hidden + [K]


def get_output_size(P):
    """Neurónios de saída: 1 (sigmoide) no binário, K (softmax) no multiclasse."""
    return 1 if P["task"] == "binary" else P["K"]


@functools.lru_cache(maxsize=None)
def get_parameter_slices(layers):
    """Posições de cada Wk e bk dentro de theta (layers como tuplo)."""
    out, pos = [], 0
    for a, b in zip(layers[:-1], layers[1:]):
        out.append((pos, pos + a * b, pos + a * b + b, a, b))
        pos += a * b + b
    return tuple(out)


def count_params(layers):
    """Número total de pesos e bias."""
    return get_parameter_slices(tuple(layers))[-1][2]


def init_params(layers, seed):
    """Glorot/Xavier normal: W ~ N(0, 2 / (n_in + n_out)), b = 0."""
    rng = np.random.default_rng(seed)
    theta = np.zeros(count_params(layers))
    for i, j, _, a, b in get_parameter_slices(tuple(layers)):
        theta[i:j] = rng.standard_normal(a * b) * np.sqrt(2 / (a + b))
    return theta


def predict_logits(theta, layers, X):
    """Pré-ativações da saída (logits), (n, saída)."""
    sl = get_parameter_slices(tuple(layers))
    A = X
    for k, (i, j, e, a, b) in enumerate(sl):
        Z = A @ theta[i:j].reshape(a, b) + theta[j:e]
        A = np.tanh(Z) if k < len(sl) - 1 else Z
    return A


def sigmoid(z):
    """1 / (1 + exp(-z)) sem overflow."""
    return np.exp(-np.logaddexp(0, -z))


def softmax(Z):
    """Softmax por linha, estável (subtrai o máximo)."""
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def logits_to_proba(Z, task):
    """Probabilidades das K classes (n, K); no binário as colunas são [1-p, p]."""
    if task == "binary":
        return np.hstack([sigmoid(-Z), sigmoid(Z)])
    return softmax(Z)


def losses_from_logits(Z, Y, task):
    """Entropia cruzada de cada observação, calculada a partir dos logits.

    binária:     log(1 + e^z) - y z
    categórica:  logsumexp(z) - z_classe
    """
    if task == "binary":
        return (np.logaddexp(0, Z) - Y * Z)[:, 0]
    m = Z.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(Z - m).sum(axis=1))
    return lse - (Y * Z).sum(axis=1)


def sample_weights(y, class_w):
    """Peso de cada observação a partir dos pesos das classes (None = sem pesos)."""
    return None if class_w is None else class_w[y]


def loss_from_logits(Z, Y, task, w=None):
    """Perda média (ponderada por w, se for dado)."""
    e = losses_from_logits(Z, Y, task)
    return float(e.mean() if w is None else (w * e).mean())


def loss_grad(theta, layers, X, Y, task, w=None):
    """Perda e gradiente (backpropagation) em relação a todos os parâmetros.

    w: peso de cada observação (n,), ou None. Tanto na sigmoide como no softmax,
    a derivada da entropia cruzada em relação aos logits é (p - y).
    """
    sl = get_parameter_slices(tuple(layers))
    n, L = X.shape[0], len(sl)
    A = [X]
    for k, (i, j, e, a, b) in enumerate(sl):
        Z = A[-1] @ theta[i:j].reshape(a, b) + theta[j:e]
        if k < L - 1:
            A.append(np.tanh(Z))
    J = loss_from_logits(Z, Y, task, w)
    dZ = ((sigmoid(Z) if task == "binary" else softmax(Z)) - Y) / n
    if w is not None:
        dZ = dZ * w[:, None]
    g = np.empty_like(theta)
    for k in range(L - 1, -1, -1):
        i, j, e, a, b = sl[k]
        g[i:j] = (A[k].T @ dZ).ravel()
        g[j:e] = dZ.sum(axis=0)
        if k > 0:
            dZ = (dZ @ theta[i:j].reshape(a, b).T) * (1 - A[k] ** 2)
    return J, g


def check_gradient(theta, layers, X, Y, task, w=None, h=1e-5):
    """Compara o gradiente analítico com diferenças finitas centrais.

    Devolve (erro relativo máximo por parâmetro, erro relativo da norma). O
    primeiro só conta parâmetros com gradiente > 1e-6.
    """
    g = loss_grad(theta, layers, X, Y, task, w)[1]
    num = np.empty_like(g)
    t = theta.copy()
    for i in range(len(t)):
        old = t[i]
        t[i] = old + h
        jp = loss_from_logits(predict_logits(t, layers, X), Y, task, w)
        t[i] = old - h
        jm = loss_from_logits(predict_logits(t, layers, X), Y, task, w)
        t[i] = old
        num[i] = (jp - jm) / (2 * h)
    den = np.maximum(np.abs(g), np.abs(num))
    ok = den > 1e-6
    return (float(np.max(np.abs(g - num)[ok] / den[ok])),
            float(np.linalg.norm(g - num) / (np.linalg.norm(g) + np.linalg.norm(num))))


def check_all_gradients(*datasets, n_obs=60, seed=SEED):
    """Verifica o gradiente nas 3 arquiteturas, com e sem pesos, em um ou mais datasets (P)."""
    for P in datasets:
        idx = np.random.default_rng(seed).choice(len(P["Xtr"]), min(n_obs, len(P["Xtr"])), replace=False)
        X, Y, y = P["Xtr"][idx], P["Ytr"][idx], P["ytr"][idx]
        rows = []
        for arch in ARCHS:
            lay = get_layers(arch, P["d"], get_output_size(P))
            th = init_params(lay, seed)
            for name, w in (("normal", None), ("com pesos", sample_weights(y, P["class_w"]))):
                r, n = check_gradient(th, lay, X, Y, P["task"], w)
                rows.append({"arquitetura": ARCH_NAMES[arch], "perda": name, "parâmetros": count_params(lay),
                             "erro relativo máximo": r, "erro relativo da norma": n})
        print_title(P["name"], "verificação do gradiente")
        print_table(rows, f"Gradiente analítico contra diferenças finitas (saída {P['task']})",
                    decimals="{:.2e}", keys=2, group=True,
                    note=f"Maior erro relativo: {max(r['erro relativo máximo'] for r in rows):.2e}")


def report_layer_gradients(*datasets, seeds=range(1, 31)):
    """Norma do gradiente de cada Wk na rede C, com os pesos iniciais (mediana das seeds).

    Se a norma diminuir muito da saída para a entrada, há desvanecimento do gradiente.
    """
    rows = []
    for P in datasets:
        lay = get_layers("C", P["d"], get_output_size(P))
        G = [[np.linalg.norm(g[i:j]) for i, j, *_ in get_parameter_slices(tuple(lay))]
             for g in (loss_grad(init_params(lay, s), lay, P["Xtr"], P["Ytr"], P["task"])[1] for s in seeds)]
        rows.append({"dataset": P["name"], **{f"W{k + 1}": v for k, v in enumerate(np.median(np.array(G), axis=0))}})
    print_table(rows, "Rede C: norma do gradiente por camada, com os pesos iniciais",
                note="W1 é a camada junto à entrada e W11 a da saída.")


# =====================================================================
#  PASSO 5 - ALGORITMOS DE TREINO
# =====================================================================
#  Regras comuns: partem do theta0 dado; têm o mesmo orçamento em equivalentes
#  de época (1 = uma passagem pelo treino ou uma avaliação do gradiente com o
#  treino completo); devolvem os parâmetros com a menor perda de validação.
def create_history(budget):
    """Histórico com budget + 1 pontos (posição 0 = pesos iniciais)."""
    h = {k: np.full(budget + 1, np.nan) for k in ("train", "val", "val_f1", "time")}
    h.update(best_val=np.inf, best_epoch=0, n_grad=0, n_iter=0, failed=False, stop="orçamento")
    return h


def evaluate_validation(theta, layers, Xva, Yva, task, wva):
    """Perda e macro-F1 na validação."""
    Z = predict_logits(theta, layers, Xva)
    if task == "binary":
        yt, yp, K = Yva[:, 0].astype(int), (Z[:, 0] >= 0).astype(int), 2
    else:
        yt, yp, K = Yva.argmax(axis=1), Z.argmax(axis=1), Z.shape[1]
    cm = confusion_matrix(yt, yp, K)
    f1 = 2 * np.diag(cm) / np.maximum(cm.sum(axis=0) + cm.sum(axis=1), 1)
    return loss_from_logits(Z, Yva, task, wva), float(f1.mean())


def train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, opts, use_adam):
    """Núcleo comum do mini-batch GD e do Adam.

    opts pode ter "task", "wtr" e "wva" (pesos das observações) além das
    definições de DEFAULT_OPTS. Os mini-lotes são baralhados em cada época.
    """
    o = {**DEFAULT_OPTS, **opts}
    task, wtr, wva = o["task"], o.get("wtr"), o.get("wva")
    rng = np.random.default_rng([o["seed"], 1])      # independente da inicialização dos pesos
    n, B = Xtr.shape[0], o["batch"]
    theta, best = theta0.copy(), theta0.copy()
    h = create_history(o["budget"])
    m, v, t = np.zeros_like(theta), np.zeros_like(theta), 0
    t0 = time.perf_counter()
    for ep in range(o["budget"] + 1):
        if ep > 0:
            perm = rng.permutation(n)
            for s in range(0, n, B):
                idx = perm[s:s + B]
                g = loss_grad(theta, layers, Xtr[idx], Ytr[idx], task,
                              None if wtr is None else wtr[idx])[1]
                if use_adam:
                    t += 1
                    m = o["beta1"] * m + (1 - o["beta1"]) * g
                    v = o["beta2"] * v + (1 - o["beta2"]) * g * g
                    mh = m / (1 - o["beta1"] ** t)
                    vh = v / (1 - o["beta2"] ** t)
                    theta = theta - o["lr"] * mh / (np.sqrt(vh) + o["eps"])
                else:
                    theta = theta - o["lr"] * g
            h["n_grad"] += 1
        jt = loss_from_logits(predict_logits(theta, layers, Xtr), Ytr, task, wtr)
        jv, f1 = evaluate_validation(theta, layers, Xva, Yva, task, wva)
        h["train"][ep], h["val"][ep], h["val_f1"][ep] = jt, jv, f1
        h["time"][ep] = time.perf_counter() - t0
        if not np.isfinite(jt) or jt > 1e6:
            h["failed"], h["stop"] = True, "divergiu"
            break
        if jv < h["best_val"]:
            h["best_val"], h["best_epoch"], best = jv, ep, theta.copy()
    h["elapsed"] = time.perf_counter() - t0
    return best, h


def train_gd(theta0, layers, Xtr, Ytr, Xva, Yva, opts):
    """Mini-batch gradient descent: theta <- theta - lr * g."""
    return train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, opts, use_adam=False)


def train_adam(theta0, layers, Xtr, Ytr, Xva, Yva, opts):
    """Adam: médias móveis do gradiente e do seu quadrado, com correção de enviesamento."""
    return train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, opts, use_adam=True)


def update_inverse_hessian(H, s, yk, sy, block=512):
    """Atualização BFGS de H (inversa da Hessiana), feita no próprio array.

    H <- H + (s'y + y'Hy)/(s'y)^2 ss' - (Hy s' + s y'H)/(s'y) = H + s u' + u s',
    por blocos de linhas para não criar outra matriz p x p em memória.
    """
    Hy = H @ yk
    u = 0.5 * (sy + yk @ Hy) / sy ** 2 * s - Hy / sy
    left, right = np.column_stack([s, u]), np.vstack([u, s])
    for i in range(0, len(s), block):
        H[i:i + block] += left[i:i + block] @ right


def train_bfgs(theta0, layers, Xtr, Ytr, Xva, Yva, opts):
    """BFGS com o treino completo e line search de backtracking (Armijo).

    - direção d = -H g; se não for de descida, H volta à identidade
    - passo a = 1, 1/2, 1/4, ... até J(theta + a d) <= J + c1 a g'd
    - se a line search falhar com H != I, recomeça com H = I; se falhar também
      com -g, o treino para
    - H só é atualizada se s'y > 1e-10 ||s|| ||y|| (continua definida positiva);
      na 1ª atualização começa em (s'y / y'y) I
    Cada avaliação de perda e gradiente custa 1 equivalente de época, incluindo
    as da line search. h["theta_last"] guarda também os últimos parâmetros.
    """
    o = {**DEFAULT_OPTS, **opts}
    task, wtr, wva = o["task"], o.get("wtr"), o.get("wva")
    theta, best = theta0.copy(), theta0.copy()
    p, budget = len(theta), o["budget"]
    h = create_history(budget)
    t0 = time.perf_counter()
    H = np.eye(p)
    h_is_identity = True
    J, g = loss_grad(theta, layers, Xtr, Ytr, task, wtr)
    jv, f1 = evaluate_validation(theta, layers, Xva, Yva, task, wva)
    h["train"][0], h["val"][0], h["val_f1"][0], h["time"][0] = J, jv, f1, 0.0
    h["best_val"], h["n_grad"] = jv, 1
    cost, last = 1, 0
    while cost < budget:
        if np.linalg.norm(g) < o["grad_tol"]:
            h["stop"] = "tolerância do gradiente"
            break
        if h["n_iter"] >= o["max_iter"]:
            h["stop"] = "máx. iterações"
            break
        d = -(H @ g)
        gd = g @ d
        if gd >= 0:
            H, h_is_identity = np.eye(p), True
            d, gd = -g, -(g @ g)
        a, ok = 1.0, False
        for _ in range(o["max_ls"]):
            theta_new = theta + a * d
            Jn, gn = loss_grad(theta_new, layers, Xtr, Ytr, task, wtr)
            cost += 1
            if np.isfinite(Jn) and Jn <= J + o["c1"] * a * gd:
                ok = True
                break
            if cost >= budget:
                break
            a /= 2
        if not ok:
            if cost >= budget:
                break
            if not h_is_identity:
                H, h_is_identity = np.eye(p), True
                continue
            h["stop"] = "line search"
            break
        s, yk = theta_new - theta, gn - g
        sy = s @ yk
        if sy > 1e-10 * np.linalg.norm(s) * np.linalg.norm(yk):
            if h_is_identity:
                H = (sy / (yk @ yk)) * np.eye(p)
            update_inverse_hessian(H, s, yk, sy)
            h_is_identity = False
        theta, J, g = theta_new, Jn, gn
        h["n_iter"] += 1
        jv, f1 = evaluate_validation(theta, layers, Xva, Yva, task, wva)
        # os equivalentes gastos na line search ficam com os valores do ponto anterior
        for key, val in (("train", J), ("val", jv), ("val_f1", f1), ("time", time.perf_counter() - t0)):
            h[key][last + 1:cost] = h[key][last]
            h[key][cost] = val
        last = cost
        if jv < h["best_val"]:
            h["best_val"], h["best_epoch"], best = jv, cost, theta.copy()
    h["n_grad"] = cost
    for key in ("train", "val", "val_f1", "time"):       # parou antes: curva constante até ao fim
        h[key][last + 1:] = h[key][last]
    h["elapsed"] = time.perf_counter() - t0
    h["theta_last"] = theta
    return best, h


def train(alg, theta0, layers, P, opts):
    """Treina com o algoritmo "gd", "bfgs" ou "adam" nos dados P."""
    f = {"gd": train_gd, "bfgs": train_bfgs, "adam": train_adam}[alg]
    with np.errstate(over="ignore", invalid="ignore"):     # um treino que diverge é registado, não avisa
        return f(theta0, layers, P["Xtr"], P["Ytr"], P["Xva"], P["Yva"], {**opts, "task": P["task"]})


# =====================================================================
#  PASSO 5 - MÉTRICAS
# =====================================================================
def confusion_matrix(y, yp, K):
    """Matriz de confusão (K, K): linhas = classe real, colunas = classe prevista."""
    return np.bincount(K * y + yp, minlength=K * K).reshape(K, K)


def safe_divide(a, b):
    """a / b, com 0 onde b = 0 (ex.: precisão de uma classe nunca prevista)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def compute_metrics(y, yp, K):
    """Accuracy, balanced accuracy, precisão/recall/F1 por classe e médias micro, macro e ponderada."""
    cm = confusion_matrix(y, yp, K)
    tp, pred, real = np.diag(cm), cm.sum(axis=0), cm.sum(axis=1)
    prec, rec = safe_divide(tp, pred), safe_divide(tp, real)
    f1 = safe_divide(2 * tp, pred + real)
    mp, mr = tp.sum() / pred.sum(), tp.sum() / real.sum()
    return {"cm": cm, "accuracy": tp.sum() / cm.sum(), "balanced_accuracy": rec[real > 0].mean(),
            "precision": prec, "recall": rec, "f1": f1,
            "macro_precision": prec.mean(), "macro_recall": rec.mean(), "macro_f1": f1.mean(),
            "micro_precision": mp, "micro_recall": mr, "micro_f1": 2 * mp * mr / max(mp + mr, 1e-300),
            "weighted_f1": (f1 * real).sum() / real.sum()}


def cumulative_counts(y, score):
    """TP e FP acumulados para cada limiar distinto, por ordem decrescente do score."""
    o = np.argsort(-score, kind="stable")
    s, yy = score[o], y[o]
    end = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)     # observações empatadas ficam juntas
    tp = np.cumsum(yy)[end]
    return tp, end + 1 - tp, s[end]


def roc_curve(y, score):
    """Curva ROC: (taxa de falsos positivos, taxa de verdadeiros positivos)."""
    tp, fp, _ = cumulative_counts(y, score)
    return np.r_[0, fp / max(fp[-1], 1)], np.r_[0, tp / max(tp[-1], 1)]


def roc_auc(y, score):
    """Área sob a curva ROC (regra dos trapézios)."""
    x, t = roc_curve(y, score)
    return float(np.sum(np.diff(x) * (t[1:] + t[:-1]) / 2))


def precision_recall_curve(y, score):
    """Curva precisão-recall: (recall, precisão), com o ponto inicial (0, 1)."""
    tp, fp, _ = cumulative_counts(y, score)
    return np.r_[0, tp / tp[-1]], np.r_[1, tp / (tp + fp)]


def average_precision(y, score):
    """Average precision = soma de (R_i - R_{i-1}) * P_i."""
    r, p = precision_recall_curve(y, score)
    return float(np.sum(np.diff(r) * p[1:]))


def select_threshold(y, score):
    """Limiar que maximiza o F1 da classe positiva (usar só com a validação).

    O limiar devolvido fica a meio entre dois scores consecutivos.
    """
    tp, fp, s = cumulative_counts(y, score)
    f1 = 2 * tp / (tp + fp + y.sum())
    i = int(np.argmax(f1))
    return float((s[i] + s[i + 1]) / 2) if i + 1 < len(s) else float(s[i])


def check_metrics_against_sklearn(P, seed=SEED):
    """Treina uma rede A com Adam e compara as nossas métricas (validação) com o scikit-learn."""
    from sklearn import metrics as skm
    lay = get_layers("A", P["d"], get_output_size(P))
    th, _ = train("adam", init_params(lay, seed), lay, P, {"budget": 20, "lr": 0.003, "seed": seed})
    pr = logits_to_proba(predict_logits(th, lay, P["Xva"]), P["task"])
    y, yp, labels = P["yva"], pr.argmax(axis=1), range(P["K"])
    m = compute_metrics(y, yp, P["K"])
    dif = {"matriz de confusão": np.abs(m["cm"] - skm.confusion_matrix(y, yp, labels=labels)).max(),
           "accuracy": abs(m["accuracy"] - skm.accuracy_score(y, yp)),
           "balanced accuracy": abs(m["balanced_accuracy"] - skm.balanced_accuracy_score(y, yp)),
           "entropia cruzada": abs(loss_from_logits(predict_logits(th, lay, P["Xva"]), P["Yva"], P["task"])
                                   - skm.log_loss(y, pr, labels=labels))}
    for ours, avg in ((None, None), ("macro", "macro"), ("micro", "micro")):
        ref = skm.precision_recall_fscore_support(y, yp, labels=labels, average=avg, zero_division=0)
        for i, k in enumerate(("precision", "recall", "f1")):
            key = k if ours is None else f"{ours}_{k}"
            dif[key + (" por classe" if ours is None else "")] = np.max(np.abs(m[key] - ref[i]))
    dif["weighted_f1"] = abs(m["weighted_f1"] - skm.f1_score(y, yp, average="weighted"))
    if P["task"] == "binary":
        dif["ROC-AUC"] = abs(roc_auc(y, pr[:, 1]) - skm.roc_auc_score(y, pr[:, 1]))
        dif["average precision"] = abs(average_precision(y, pr[:, 1])
                                       - skm.average_precision_score(y, pr[:, 1]))
    print_table([{"métrica": k, "diferença": float(v)} for k, v in dif.items()],
                "As nossas métricas contra as do scikit-learn (diferença absoluta)", decimals="{:.1e}",
                note=f"Diferença máxima: {max(float(v) for v in dif.values()):.1e}")


# =====================================================================
#  EXECUÇÃO DAS EXPERIÊNCIAS (em paralelo)
# =====================================================================
def run_task(task):
    """Uma run: inicializa, treina e, se pedido, avalia no teste.

    task: dicionário com P, arch, alg, seed, lr, budget, weighted e test.
    """
    P = task["P"]
    lay = get_layers(task["arch"], P["d"], get_output_size(P))
    opts = {"budget": task["budget"], "seed": task["seed"], "lr": task["lr"]}
    if task["weighted"]:
        opts["wtr"] = sample_weights(P["ytr"], P["class_w"])
        opts["wva"] = sample_weights(P["yva"], P["class_w"])
    th, h = train(task["alg"], init_params(lay, task["seed"]), lay, P, opts)
    h.pop("theta_last", None)
    r = {k: task[k] for k in ("arch", "alg", "seed", "lr", "weighted")}
    r.update(dataset=P["name"], hist=h)
    r["best_f1_epoch"] = int(np.nanargmax(h["val_f1"]))
    if task["test"]:
        r.update(evaluate_on_test(th, lay, P))
    return r


def evaluate_on_test(theta, layers, P):
    """Métricas no teste. No binário também com o limiar escolhido na VALIDAÇÃO."""
    Z = predict_logits(theta, layers, P["Xte"])
    pr = logits_to_proba(Z, P["task"])
    y, K = P["yte"], P["K"]
    r = {"m": compute_metrics(y, pr.argmax(axis=1), K),
         "ce": loss_from_logits(Z, P["Yte"], P["task"]), "proba": pr}
    r["collapsed"] = bool(np.max(r["m"]["cm"].sum(axis=0)) == len(y))
    if P["task"] == "binary":
        s = pr[:, 1]
        thr = select_threshold(P["yva"], logits_to_proba(predict_logits(theta, layers, P["Xva"]),
                                                         "binary")[:, 1])
        r.update(auc=roc_auc(y, s), ap=average_precision(y, s), thr=thr,
                 m_thr=compute_metrics(y, (s >= thr).astype(int), K))
    return r


def run_tasks(tasks, cfg, label):
    """Treina todas as tarefas em paralelo e devolve os resultados pela mesma ordem.

    Os treinos são sempre feitos de raiz: nada é lido nem guardado no disco.
    Cada processo usa 1 thread, para os tempos serem comparáveis entre runs.
    """
    t0 = time.perf_counter()
    if cfg["n_jobs"] == 1:
        res = [run_task(t) for t in tasks]
    else:
        for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[v] = "1"                    # herdado pelos processos filhos
        with ProcessPoolExecutor(cfg["n_jobs"]) as ex:
            res = list(ex.map(run_task, tasks))
    wall = time.perf_counter() - t0
    cfg.setdefault("wall", {})[label] = wall
    print(f"[{label}: {len(tasks)} treinos feitos em {wall:.0f} s]\n")
    return res


def report_total_time(cfg, t_start):
    """Tempo de cada bloco de treinos e tempo desta execução do notebook."""
    wall = cfg.get("wall", {})
    print_title("Estudo completo", "tempos")
    print_table([{"treinos": k, "minutos": v / 60} for k, v in wall.items()]
                + [{"treinos": "total", "minutos": sum(wall.values()) / 60}], decimals=1)
    print_note(f"Esta execução do notebook demorou {(time.perf_counter() - t_start) / 60:.1f} min, com todos os "
               f"treinos feitos de raiz.")


# =====================================================================
#  PASSO 6 - AFINAÇÃO DO LEARNING RATE (validação cruzada estratificada)
# =====================================================================
def tune_learning_rates(D, parts, cfg):
    """Escolhe o learning rate do GD e do Adam para cada arquitetura.

    Validação cruzada estratificada com k folds sobre treino + validação (o teste
    nunca entra). Em cada fold o pré-processamento é ajustado só na parte de
    treino do fold; o fold f usa a seed 42 + f (fora de 1 a 30), o que dá k
    repetições por valor. Critério: menor mediana da melhor entropia cruzada de
    validação. Se o escolhido ficar no limite da grelha, a grelha é alargada.
    Devolve {(arch, alg): {"lr", "table", "runs"}}.
    """
    pool = np.sort(np.concatenate([parts["tr"], parts["va"]]))
    folds = [build_data(D, {"tr": a, "va": b})
             for a, b in stratified_kfold(D["y"], pool, cfg["k_folds"], SEED)]
    grids = {(a, g): list(cfg["lr_grid"][g]) for a in ARCHS for g in ("gd", "adam")}
    T = {k: {"runs": []} for k in grids}
    todo = {k: list(v) for k, v in grids.items()}
    for step in range(cfg["max_grid_ext"] + 1):
        tasks = [{"P": P, "arch": a, "alg": g, "seed": SEED + f, "lr": float(lr), "budget": cfg["budget"],
                  "weighted": False, "test": False}
                 for (a, g), lrs in todo.items() for lr in lrs for f, P in enumerate(folds)]
        if not tasks:
            break
        for r in run_tasks(tasks, cfg, f"{D['name'].lower()}_tuning_{step}"):
            T[(r["arch"], r["alg"])]["runs"].append(r)
        todo = {}
        for key, t in T.items():
            t["table"] = summarize_tuning(t["runs"])
            i = int(t["table"]["mediana"].to_numpy().argmin())
            lrs = t["table"].index.to_numpy()
            t["lr"] = float(lrs[i])
            t["edge"] = i in (0, len(lrs) - 1)
            if t["edge"]:
                todo[key] = [lrs[0] / np.sqrt(10) if i == 0 else lrs[-1] * np.sqrt(10)]
    return T


def summarize_tuning(runs):
    """Tabela por learning rate: mediana, mínimo e máximo da melhor perda de validação."""
    df = pd.DataFrame([{"lr": r["lr"], "v": r["hist"]["best_val"], "ep": r["hist"]["best_epoch"],
                        "f": r["hist"]["failed"]} for r in runs])
    g = df.groupby("lr")
    return pd.DataFrame({"mediana": g["v"].median(), "min": g["v"].min(), "max": g["v"].max(),
                         "melhor época (mediana)": g["ep"].median(), "divergiram": g["f"].sum()})


def report_tuning(D, T, cfg):
    """Mediana da validação por learning rate, valores escolhidos e figura."""
    print_title(D["name"], "afinação do learning rate")
    for g in ("gd", "adam"):
        lrs = sorted({lr for a in ARCHS for lr in T[(a, g)]["table"].index})
        rows = []
        for a in ARCHS:
            med = T[(a, g)]["table"]["mediana"]
            rows.append({"rede": a, **{f"{lr:.2g}": f"{med[lr]:.4f}{'*' if lr == T[(a, g)]['lr'] else ' '}"
                                       if lr in med.index else "- " for lr in lrs}})
        print_table(rows, f"{ALG_NAMES[g]}: mediana da melhor entropia cruzada de validação, por learning rate",
                    note="* = escolhido")
    print_table([{"rede": a, **{ALG_NAMES[g]: f"{T[(a, g)]['lr']:.3g}"
                                + (" (limite da grelha)" if T[(a, g)]["edge"] else "") for g in ("gd", "adam")}}
                 for a in ARCHS], "Learning rates escolhidos")
    fig, axs = create_figure(1, 3, figsize=(14, 4), sharey=True)
    for ax, a in zip(axs, ARCHS):
        for g in ("gd", "adam"):
            t = T[(a, g)]["table"]
            x = t.index.to_numpy()
            ax.errorbar(x, t["mediana"], yerr=[t["mediana"] - t["min"], t["max"] - t["mediana"]],
                        marker="o", capsize=3, color=ALG_COLORS[g], label=ALG_NAMES[g])
            ax.plot(T[(a, g)]["lr"], t.loc[T[(a, g)]["lr"], "mediana"], "*", ms=17, mfc="gold", mec="k")
        ax.set_xscale("log")
        ax.set_xlabel("learning rate")
        ax.set_title(ARCH_NAMES[a])
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("melhor entropia cruzada de validação")
    axs[0].legend()
    fig.suptitle(f"{D['name']} - afinação (mediana e min-max dos {cfg['k_folds']} folds; estrela = escolhido)")
    finish_figure(fig, f"{D['name'].lower()}_afinacao", cfg["fig_dir"])


def print_tuning_runs(D, T):
    """Resultados de todas as runs da afinação, uma tabela por rede e algoritmo."""
    print_title(D["name"], f"todas as runs da afinação ({sum(len(t['runs']) for t in T.values())})")
    print_note("CE val = melhor entropia cruzada de validação da run; época = época em que foi atingida; "
               "aval. = avaliações do gradiente.")
    print()
    for (a, g), t in T.items():
        print_table([{"lr": f"{r['lr']:.2g}", "seed": r["seed"], "CE val": r["hist"]["best_val"],
                      "época": r["hist"]["best_epoch"], "aval.": r["hist"]["n_grad"],
                      "tempo (s)": r["hist"]["elapsed"], "divergiu": r["hist"]["failed"]}
                     for r in sorted(t["runs"], key=lambda r: (r["lr"], r["seed"]))],
                    f"Rede {a}, {ALG_NAMES[g]}", decimals={"CE val": 5, "tempo (s)": 2}, group=True)


# =====================================================================
#  PASSOS 7 E 8 - EXPERIÊNCIAS FINAIS E DESEQUILÍBRIO
# =====================================================================
def run_final(P, T, cfg, algs=ALGS, archs=ARCHS, weighted=False, label="final"):
    """Runs finais: a run k usa os pesos iniciais da seed k nos 3 algoritmos (emparelhadas)."""
    tasks = [{"P": P, "arch": a, "alg": g, "seed": s, "lr": T[(a, g)]["lr"] if g != "bfgs" else None,
              "budget": cfg["budget"], "weighted": weighted, "test": True}
             for g in algs for a in archs for s in cfg["seeds"]]
    return run_tasks(tasks, cfg, f"{P['name'].lower()}_{label}")


def select_runs(runs, arch, alg):
    """Runs de uma combinação arquitetura x algoritmo."""
    return [r for r in runs if r["arch"] == arch and r["alg"] == alg]


def get_values(runs, *keys):
    """Valor de cada run, seguindo as chaves (ex.: get_values(R, "m", "macro_f1"))."""
    out = []
    for r in runs:
        for k in keys:
            r = r[k]
        out.append(r)
    return np.array(out)


def print_all_runs(P, runs):
    """Resultados de cada run: métricas no teste e treino, uma secção por rede e algoritmo."""
    binary = P["task"] == "binary"
    stops = {"orçamento": "orçam.", "tolerância do gradiente": "grad.", "line search": "l. search"}
    print_title(P["name"], f"todas as runs ({len(runs)})")
    print_items([("Classes", ", ".join(f"{k} = {c}" for k, c in enumerate(P["classes"]))),
                 ("P, R, F1", "precision, recall e F1 de cada classe"),
                 ("b.acc, mF1, CE", "balanced accuracy, macro-F1 e entropia cruzada no teste"),
                 ("CE val, ép.", "melhor entropia cruzada de validação e a sua época"),
                 ("ép.F1", "época do melhor macro-F1 de validação"),
                 ("aval.", "avaliações do gradiente"),
                 ("s", "tempo de treino em segundos"),
                 ("fim", "orçam. = fim do orçamento; grad. = tolerância do gradiente; divergiu = run falhada; "
                         "colapso = prevê sempre a mesma classe"),
                 ("confusão", "linhas da matriz de confusão, separadas por /")]
                + ([("lim., *", "limiar escolhido na validação e métricas com esse limiar")] if binary else []),
                "Legenda")
    for a, g in dict.fromkeys((r["arch"], r["alg"]) for r in runs):
        test, fit = [], []
        for r in select_runs(runs, a, g):
            m, h = r["m"], r["hist"]
            row = {"seed": r["seed"], "acc": m["accuracy"], "b.acc": m["balanced_accuracy"], "mF1": m["macro_f1"],
                   "CE": r["ce"]}
            for k in range(P["K"]):
                row.update({f"P{k}": m["precision"][k], f"R{k}": m["recall"][k], f"F1_{k}": m["f1"][k]})
            row2 = {"seed": r["seed"]}
            if binary:
                row.update(AUC=r["auc"], AP=r["ap"])
                row2.update({"lim.": r["thr"], "mF1*": r["m_thr"]["macro_f1"],
                             "P1*": r["m_thr"]["precision"][1], "R1*": r["m_thr"]["recall"][1]})
            row2.update({"CE val": h["best_val"], "ép.": h["best_epoch"], "ép.F1": r["best_f1_epoch"],
                         "aval.": h["n_grad"], "s": h["elapsed"],
                         "fim": stops.get(h["stop"], h["stop"]) + ("+colapso" if r["collapsed"] else ""),
                         "confusão": "/".join(" ".join(map(str, line)) for line in m["cm"])})
            test.append(row)
            fit.append(row2)
        lr = next(r["lr"] for r in runs if (r["arch"], r["alg"]) == (a, g))
        name = f"Rede {a}, {ALG_NAMES[g]}" + (f" (lr = {lr:.3g})" if lr is not None else "")
        print_table(test, f"{name}: teste")
        print_table(fit, f"{name}: " + ("limiar, treino e confusão" if binary else "treino e confusão"),
                    decimals={"s": 1})


def embed_histories(P, T, digits=5, **blocks):
    """Guarda dentro do notebook as curvas completas de todas as runs de um dataset.

    Devolve um objeto que o Jupyter mostra como ligação para um ficheiro .npz
    (contido na própria saída da célula) com as perdas de treino e validação e o
    macro-F1 de validação em cada época, e as colunas que identificam cada run.
    T: resultado da afinação; blocks: nome do bloco = lista de runs.
    """
    all_runs = {"afinacao": [r for t in T.values() for r in t["runs"]], **blocks}
    runs = [(b, r) for b, rs in all_runs.items() for r in rs]
    arr = {k: np.array([[float(f"{v:.{digits}g}") for v in r["hist"][k]] for _, r in runs], np.float32)
           for k in ("train", "val", "val_f1", "time")}
    arr["block"] = np.array([b for b, _ in runs])
    for k in ("dataset", "arch", "alg", "seed"):
        arr[k] = np.array([r[k] for _, r in runs])
    arr["lr"] = np.array([np.nan if r["lr"] is None else r["lr"] for _, r in runs])
    arr["n_grad"] = np.array([r["hist"]["n_grad"] for _, r in runs])
    arr["elapsed"] = np.array([r["hist"]["elapsed"] for _, r in runs])
    buf = io.BytesIO()
    np.savez_compressed(buf, **arr)
    b64 = base64.b64encode(buf.getvalue()).decode()
    file = f"historicos_{P['name'].lower()}.npz"
    html = (f'<a download="{file}" href="data:application/octet-stream;base64,{b64}">'
            f'Descarregar os históricos completos das {len(runs)} runs ({file}, '
            f'{len(buf.getvalue()) / 1e6:.1f} MB)</a>')
    text = f"{P['name']}: históricos de {len(runs)} runs guardados na saída desta célula"

    def mimebundle(include=None, exclude=None):
        """Formato que o Jupyter usa para mostrar o objeto."""
        return {"text/plain": text, "text/html": html}

    return types.SimpleNamespace(_repr_mimebundle_=mimebundle)


def choose_algorithm(P, runs, prefer=None):
    """Algoritmo para o estudo do desequilíbrio, escolhido só com a VALIDAÇÃO.

    Ordena os algoritmos pela mediana da melhor entropia cruzada de validação em
    cada arquitetura e escolhe o de menor posição média. Em caso de empate fica
    prefer (o algoritmo já usado noutro dataset, para os estudos serem comparáveis)
    ou, sem prefer, o de menor perda média.
    """
    t = pd.DataFrame({a: {g: np.median(get_values(select_runs(runs, a, g), "hist", "best_val")) for g in ALGS}
                      for a in ARCHS}).T
    rank = t.rank(axis=1).mean()
    best = [g for g in ALGS if np.isclose(rank[g], rank.min())]
    alg = prefer if prefer in best else min(best, key=lambda g: t[g].mean())
    print_title(P["name"], "escolha do algoritmo para o estudo do desequilíbrio (só validação)")
    print_table([{"rede": a, **{ALG_NAMES[g]: f"{t.loc[a, g]:.4f}" for g in ALGS}} for a in ARCHS]
                + [{"rede": "posição média", **{ALG_NAMES[g]: f"{rank[g]:.2f}" for g in ALGS}}],
                "Mediana da melhor entropia cruzada de validação")
    print_note(f"Escolhido: {ALG_NAMES[alg]}"
               + (f" (empate entre {' e '.join(ALG_NAMES[g] for g in best)})" if len(best) > 1 else ""))
    return alg


# =====================================================================
#  MODELOS DE REFERÊNCIA
# =====================================================================
def fit_baselines(P, budget=3000):
    """Classe maioritária e regressão logística (a nossa rede sem camadas escondidas).

    A regressão logística é treinada com o nosso BFGS até convergir, só no treino e
    sem regularização; no binário o limiar é escolhido na validação.
    """
    maj = int(np.bincount(P["ytr"]).argmax())
    yp = np.full(len(P["yte"]), maj)
    prior = np.bincount(P["ytr"], minlength=P["K"]) / len(P["ytr"])
    base = {"m": compute_metrics(P["yte"], yp, P["K"]),
            "ce": float(-np.log(prior[P["yte"]]).mean())}
    lay = [P["d"], get_output_size(P)]
    _, h = train("bfgs", np.zeros(count_params(lay)), lay, P, {"budget": budget, "grad_tol": 1e-7})
    lr = evaluate_on_test(h["theta_last"], lay, P)
    lr.update(theta=h["theta_last"], layers=lay, stop=h["stop"], n_grad=h["n_grad"])
    if P["task"] == "binary":
        base.update(auc=0.5, ap=float(P["yte"].mean()))
    return {"Classe maioritária": base, "Regressão logística": lr}


def check_logistic_against_sklearn(P, B):
    """Compara a nossa regressão logística com a do scikit-learn (sem regularização)."""
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = LogisticRegression(C=np.inf, max_iter=20000, tol=1e-8).fit(P["Xtr"], P["ytr"])
    r = B["Regressão logística"]
    p_tr = sk.predict_proba(P["Xtr"])
    ce_sk = float(-np.log(p_tr[np.arange(len(P["ytr"])), P["ytr"]]).mean())
    ce = loss_from_logits(predict_logits(r["theta"], r["layers"], P["Xtr"]), P["Ytr"], P["task"])
    acc = float(np.mean(sk.predict(P["Xte"]) == P["yte"]))
    print_title(P["name"], "modelos de referência")
    print_table([{"regressão logística": "nossa", "CE de treino": ce, "accuracy de teste": r["m"]["accuracy"]},
                 {"regressão logística": "scikit-learn", "CE de treino": ce_sk, "accuracy de teste": acc}],
                "A nossa regressão logística contra a do scikit-learn",
                decimals={"CE de treino": 6, "accuracy de teste": 4},
                note=f"O nosso treino parou por {r['stop']}, ao fim de {r['n_grad']} avaliações do gradiente.")


def report_baselines(P, B):
    """Tabelas dos modelos de referência no teste."""
    rows, per_class = [], []
    for name, r in B.items():
        variants = [(name, r["m"])] + ([(name + " *", r["m_thr"])] if "m_thr" in r else [])
        for nm, m in variants:
            row = {"modelo": nm, "accuracy": m["accuracy"], "bal. acc.": m["balanced_accuracy"],
                   "macro-F1": m["macro_f1"], "CE": r["ce"]}
            if "auc" in r:
                row.update(AUC=r["auc"], AP=r["ap"])
            rows.append(row)
            per_class += [{"modelo": nm, "classe": c, "precision": m["precision"][k], "recall": m["recall"][k],
                           "F1": m["f1"][k]} for k, c in enumerate(P["classes"])]
    print_table(rows, "Modelos de referência no teste",
                note="* = limiar escolhido na validação" if P["task"] == "binary" else None)
    print_table(per_class, "Modelos de referência no teste, por classe", keys=2, group=True)


# =====================================================================
#  PASSO 9 - RESULTADOS
# =====================================================================
def mean_or_nan(v):
    """Média de v, ou NaN se não houver valores."""
    return float(np.mean(v)) if len(v) else np.nan


def format_mean_std(v):
    """'média ± desvio-padrão' com 3 casas decimais."""
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.3f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.3f}"


def plot_training_curves(P, runs, cfg, use_time=False):
    """Uma figura por arquitetura: perda de treino e de validação dos 3 algoritmos.

    Mediana e intervalo interquartil das runs, eixo vertical logarítmico.
    use_time = True: eixo horizontal em segundos (mediana do tempo acumulado).
    """
    for a in ARCHS:
        fig, axs = create_figure(1, 2, figsize=(12, 4.2), sharey=True)
        for ax, key, ttl in zip(axs, ("train", "val"), ("treino", "validação")):
            for g in ALGS:
                R = select_runs(runs, a, g)
                Y = get_values(R, "hist", key)
                q1, md, q3 = np.nanpercentile(Y, [25, 50, 75], axis=0)
                x = np.nanmedian(get_values(R, "hist", "time"), axis=0) if use_time else np.arange(Y.shape[1])
                ax.fill_between(x, q1, q3, color=ALG_COLORS[g], alpha=0.2, lw=0)
                ax.plot(x, md, color=ALG_COLORS[g], lw=1.7, label=ALG_NAMES[g])
            ax.set_yscale("log")
            if use_time:
                ax.set_xscale("log")
            ax.set_xlabel("tempo (s)" if use_time else "equivalentes de época")
            ax.set_title(ttl)
            ax.grid(alpha=0.3, which="both")
        axs[0].set_ylabel("entropia cruzada")
        axs[0].legend()
        fig.suptitle(f"{P['name']} | {ARCH_NAMES[a]} - mediana e Q1-Q3 de {len(cfg['seeds'])} runs")
        finish_figure(fig, f"{P['name'].lower()}_treino_{a}" + ("_tempo" if use_time else ""), cfg["fig_dir"])


def print_summary_tables(P, runs):
    """Tabela-resumo 3 x 3 e tabelas com as restantes métricas (média ± desvio das runs)."""
    combos = [(a, g, select_runs(runs, a, g)) for a in ARCHS for g in ALGS]

    def show(title, columns, note=None):
        """Uma linha por combinação; columns: {nome: função das runs}."""
        print_table([{"rede": a, "alg.": ALG_SHORT[g], **{n: f(R) for n, f in columns.items()}}
                     for a, g, R in combos], title, keys=2, group=True, note=note)

    def mean_std(*keys, k=None):
        """Função que dá a 'média ± desvio' de uma métrica (k: classe)."""
        return lambda R: format_mean_std(get_values(R, *keys) if k is None else get_values(R, *keys)[:, k])

    n_runs = len(runs) // len(combos)
    print_title(P["name"], f"resultados no teste ({n_runs} runs por combinação, média ± desvio-padrão)")
    show("Tabela-resumo", {
        "accuracy": mean_std("m", "accuracy"), "macro-F1": mean_std("m", "macro_f1"),
        "F1 mediano": lambda R: f"{np.median(get_values(R, 'm', 'macro_f1')):.3f}",
        "F1 melhor": lambda R: f"{get_values(R, 'm', 'macro_f1').max():.3f}",
        "F1 pior": lambda R: f"{get_values(R, 'm', 'macro_f1').min():.3f}",
        "tempo médio (s)": lambda R: f"{get_values(R, 'hist', 'elapsed').mean():.1f}"},
        "F1 mediano, melhor e pior referem-se ao macro-F1 das runs.")
    show("Médias entre classes", {
        "bal. acc.": mean_std("m", "balanced_accuracy"), "macro-P": mean_std("m", "macro_precision"),
        "macro-R": mean_std("m", "macro_recall"), "micro-P=R=F1": mean_std("m", "micro_f1"),
        "F1 ponderado": mean_std("m", "weighted_f1")})
    for k, c in enumerate(P["classes"]):
        show(f"Classe '{c}'", {"precision": mean_std("m", "precision", k=k), "recall": mean_std("m", "recall", k=k),
                               "F1": mean_std("m", "f1", k=k)})
    if P["task"] == "binary":
        show("Entropia cruzada, curvas ROC e PR, e limiar escolhido na validação", {
            "CE": mean_std("ce"), "AUC": mean_std("auc"), "AP": mean_std("ap"), "limiar": mean_std("thr")})
        c = P["classes"][1]
        show("Com o limiar escolhido na validação", {
            "accuracy": mean_std("m_thr", "accuracy"), "macro-F1": mean_std("m_thr", "macro_f1"),
            f"P {c}": mean_std("m_thr", "precision", k=1), f"R {c}": mean_std("m_thr", "recall", k=1),
            f"F1 {c}": mean_std("m_thr", "f1", k=1)})
    else:
        show("Entropia cruzada", {"CE": mean_std("ce")})


def print_training_behaviour(P, runs):
    """Convergência, custo, sobreajuste, falhas e colapsos de cada combinação."""
    loss, cost = [], []
    for a in ARCHS:
        p = count_params(get_layers(a, P["d"], get_output_size(P)))
        for g in ALGS:
            R = select_runs(runs, a, g)
            tr, va = get_values(R, "hist", "train"), get_values(R, "hist", "val")
            el, ng = get_values(R, "hist", "elapsed"), get_values(R, "hist", "n_grad")
            idx = {"rede": a, "alg.": ALG_SHORT[g]}
            loss.append({**idx, "melhor época": np.median(get_values(R, "hist", "best_epoch")),
                         "época do melhor F1": np.median(get_values(R, "best_f1_epoch")),
                         "melhor CE val": np.median(get_values(R, "hist", "best_val")),
                         "CE val final": np.nanmedian(va[:, -1]), "CE treino final": np.nanmedian(tr[:, -1])})
            cost.append({**idx, "parâmetros": p,
                         "s até à melhor época": np.median([r["hist"]["time"][r["hist"]["best_epoch"]] for r in R]),
                         "aval. do gradiente": np.median(ng), "ms por avaliação": 1000 * np.median(el / ng),
                         "runs que divergiram": int(get_values(R, "hist", "failed").sum()),
                         "runs que colapsaram": int(get_values(R, "collapsed").sum())})
    print_title(P["name"], "comportamento do treino (medianas das runs)")
    print_table(loss, "Convergência e sobreajuste", keys=2, group=True,
                decimals={"melhor época": 1, "época do melhor F1": 1})
    print_table(cost, "Custo e falhas", keys=2, group=True, decimals={"aval. do gradiente": 1},
                note="Colapso = a rede prevê sempre a mesma classe.")


def plot_confusion_matrices(P, runs, cfg):
    """Matrizes de confusão normalizadas por linha (média das runs) das 9 combinações."""
    fig, axs = create_figure(3, 3, figsize=(10, 9.5))
    for i, a in enumerate(ARCHS):
        for j, g in enumerate(ALGS):
            cm = get_values(select_runs(runs, a, g), "m", "cm").astype(float)
            M = (cm / cm.sum(axis=2, keepdims=True)).mean(axis=0)
            ax = axs[i, j]
            ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
            for r in range(P["K"]):
                for c in range(P["K"]):
                    ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center",
                            color="white" if M[r, c] > 0.55 else "black")
            ax.set_xticks(range(P["K"]), P["classes"], fontsize=8)
            ax.set_yticks(range(P["K"]), P["classes"], fontsize=8, rotation=90, va="center")
            ax.set_title(f"{a} | {ALG_NAMES[g]}", fontsize=10)
            if j == 0:
                ax.set_ylabel("real")
            if i == 2:
                ax.set_xlabel("prevista")
    fig.suptitle(f"{P['name']} - matrizes de confusão no teste (normalizadas por linha, média das runs)")
    fig.tight_layout()
    finish_figure(fig, f"{P['name'].lower()}_confusao", cfg["fig_dir"])


def compute_boxplot_stats(v):
    """Quartis, bigodes (regra 1.5*IQR) e outliers."""
    v = np.sort(np.asarray(v, float)[~np.isnan(np.asarray(v, float))])
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    inside = v[(v >= lo) & (v <= hi)]
    return {"q1": q1, "med": med, "q3": q3, "lo": inside[0], "hi": inside[-1], "out": v[(v < lo) | (v > hi)]}


def draw_boxplot(ax, v, pos, color, width=0.3):
    """Desenha um box plot com retângulo e linhas (sem plt.boxplot)."""
    s = compute_boxplot_stats(v)
    ax.fill([pos - width, pos + width, pos + width, pos - width], [s["q1"], s["q1"], s["q3"], s["q3"]],
            facecolor=color, alpha=0.6, edgecolor="k", lw=0.8)
    ax.plot([pos - width, pos + width], [s["med"]] * 2, "k-", lw=2)
    for a, b in ((s["lo"], s["q1"]), (s["q3"], s["hi"])):
        ax.plot([pos, pos], [a, b], "k-", lw=0.8)
    for e in (s["lo"], s["hi"]):
        ax.plot([pos - width / 2, pos + width / 2], [e, e], "k-", lw=0.8)
    ax.plot([pos] * len(s["out"]), s["out"], ".", color="0.35", ms=4)


def plot_f1_boxplots(P, runs, B, cfg):
    """Box plots do macro-F1 de teste das 9 combinações, com os modelos de referência."""
    fig, ax = create_figure(figsize=(10, 4.4))
    ticks, labels = [], []
    for i, a in enumerate(ARCHS):
        for j, g in enumerate(ALGS):
            pos = 3.6 * i + j
            draw_boxplot(ax, get_values(select_runs(runs, a, g), "m", "macro_f1"), pos, ALG_COLORS[g])
            ticks.append(pos)
            labels.append(f"{a}\n{g.upper() if g != 'adam' else 'Adam'}")
    for (name, r), ls in zip(B.items(), (":", "--")):
        ax.axhline(r["m"]["macro_f1"], color="k", ls=ls, lw=1.2, label=name)
    ax.set_xticks(ticks, labels)
    ax.set_ylabel("macro-F1 no teste")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.set_title(f"{P['name']} - macro-F1 no teste ({len(cfg['seeds'])} runs por combinação)")
    finish_figure(fig, f"{P['name'].lower()}_boxplots", cfg["fig_dir"])


def get_best_algorithm(runs, arch):
    """Melhor algoritmo de uma arquitetura, pela mediana da perda de VALIDAÇÃO."""
    return min(ALGS, key=lambda g: np.median(get_values(select_runs(runs, arch, g), "hist", "best_val")))


def get_median_run(runs, arch, alg):
    """Run cujo macro-F1 de teste está mais perto da mediana (só para desenhar)."""
    R = select_runs(runs, arch, alg)
    f = get_values(R, "m", "macro_f1")
    return R[int(np.argmin(np.abs(f - np.median(f))))]


def plot_roc_pr(P, runs, B, cfg):
    """Curvas ROC e precisão-recall da run mediana de cada arquitetura (melhor algoritmo)."""
    fig, axs = create_figure(1, 2, figsize=(12, 5))
    items = []
    for a, col in zip(ARCHS, ("#0072B2", "#D55E00", "#009E73")):
        g = get_best_algorithm(runs, a)
        r = get_median_run(runs, a, g)
        items.append((f"{a} ({ALG_NAMES[g]}, seed {r['seed']})", r, col, "-"))
    items.append(("Regressão logística", B["Regressão logística"], "k", "--"))
    for name, r, col, ls in items:
        s = r["proba"][:, 1]
        axs[0].plot(*roc_curve(P["yte"], s), color=col, ls=ls, label=f"{name}: AUC {r['auc']:.3f}")
        rec, prec = precision_recall_curve(P["yte"], s)
        axs[1].step(rec, prec, where="pre", color=col, ls=ls, label=f"{name}: AP {r['ap']:.3f}")
    axs[0].plot([0, 1], [0, 1], ":", color="0.5")
    axs[1].axhline(P["yte"].mean(), ls=":", color="0.5")
    for ax, t, x, y in ((axs[0], "ROC", "taxa de falsos positivos", "recall"),
                        (axs[1], "Precisão-recall", "recall", "precisão")):
        ax.set(title=t, xlabel=x, ylabel=y, xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{P['name']} - teste (pontilhado = classificador aleatório)")
    finish_figure(fig, f"{P['name'].lower()}_roc_pr", cfg["fig_dir"])


def plot_per_class_bars(P, runs, cfg):
    """Precisão, recall e F1 por classe (média ± desvio), com o melhor algoritmo de cada rede."""
    fig, axs = create_figure(1, 3, figsize=(14, 4), sharey=True)
    for ax, a in zip(axs, ARCHS):
        g = get_best_algorithm(runs, a)
        R = select_runs(runs, a, g)
        for i, (key, name, col) in enumerate((("precision", "precisão", "#56B4E9"),
                                              ("recall", "recall", "#E69F00"), ("f1", "F1", "#555555"))):
            V = get_values(R, "m", key)
            x = np.arange(P["K"]) + 0.27 * (i - 1)
            ax.bar(x, V.mean(axis=0), 0.25, yerr=V.std(axis=0), capsize=3, color=col, label=name)
        ax.set_xticks(range(P["K"]), P["classes"])
        ax.set_title(f"{ARCH_NAMES[a]} ({ALG_NAMES[g]})")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"{P['name']} - métricas por classe no teste")
    finish_figure(fig, f"{P['name'].lower()}_por_classe_metricas", cfg["fig_dir"])


def print_run_counts(runs, B):
    """Runs acima da regressão logística, runs com a mesma melhor época na perda e no F1, e a pior run."""
    ref = B["Regressão logística"]["m"]["macro_f1"]
    rows = []
    for a in ARCHS:
        for g in ALGS:
            R = select_runs(runs, a, g)
            rows.append({"rede": a, "alg.": ALG_SHORT[g], "runs": len(R),
                         "acima da regressão logística": int((get_values(R, "m", "macro_f1") > ref).sum()),
                         "mesma época na perda e no F1": sum(r["hist"]["best_epoch"] == r["best_f1_epoch"]
                                                             for r in R)})
    print_table(rows, f"Runs acima da regressão logística (macro-F1 = {ref:.3f})", keys=2, group=True)
    w = min(runs, key=lambda r: r["m"]["macro_f1"])
    print_items([("Combinação", f"rede {w['arch']}, {ALG_NAMES[w['alg']]}, seed {w['seed']}"),
                 ("Accuracy", f"{w['m']['accuracy']:.3f}"), ("Macro-F1", f"{w['m']['macro_f1']:.3f}"),
                 ("Confusão", w["m"]["cm"].astype(int).tolist())], "Pior run")


def report_results(P, runs, B, cfg):
    """Todas as tabelas e figuras do passo 9 para um dataset."""
    print_summary_tables(P, runs)
    print_training_behaviour(P, runs)
    print_run_counts(runs, B)
    plot_training_curves(P, runs, cfg)
    plot_training_curves(P, runs, cfg, use_time=True)
    plot_confusion_matrices(P, runs, cfg)
    plot_f1_boxplots(P, runs, B, cfg)
    if P["task"] == "binary":
        plot_roc_pr(P, runs, B, cfg)
    else:
        plot_per_class_bars(P, runs, cfg)


def print_recognised_cases(D, rare, recognised, name, arch):
    """Medianas das numéricas nos casos da classe rara que a rede reconhece e nos que falha."""
    state = pd.Series(np.where(recognised, "reconhecidos", "falhados"))
    n = state.value_counts()
    t = rare[D["inputs"]["numeric"]].reset_index(drop=True).groupby(state).median().T
    t.columns = [f"{c} (n = {n[c]})" for c in t.columns]
    t.insert(0, "variável", t.index)
    print_table(t, f"Casos '{name}' reconhecidos ou não na maioria das runs da rede {arch} (medianas)",
                decimals="{:.5g}")


def print_rare_class(D, parts, P, runs, weighted, B, alg):
    """Classificação dos casos da classe mais rara no teste, com e sem pesos."""
    y, k = P["yte"], int(np.bincount(P["ytr"]).argmin())
    name, te = P["classes"][k], D["df"].iloc[parts["te"]].reset_index(drop=True)
    rows = [{"modelo": "Regressão logística", **dict(zip(P["classes"], B["Regressão logística"]["m"]["f1"]))}]
    for a in ARCHS:
        rows.append({"modelo": f"Rede {a}, {ALG_NAMES[alg]}",
                     **dict(zip(P["classes"], get_values(select_runs(runs, a, alg), "m", "f1").mean(axis=0)))})
    print_table(rows, "F1 por classe no teste (média das runs)")
    rows = []
    for a in ARCHS:
        for nm, S in (("sem pesos", runs), ("com pesos", weighted)):
            c = np.mean([m[k] / m[k].sum() for m in get_values(select_runs(S, a, alg), "m", "cm")], axis=0)
            rows.append({"rede": a, "variante": nm, **{f"previsto {n}": v for n, v in zip(P["classes"], c)}})
    print_table(rows, f"Como são classificados os casos '{name}' (fração, média das runs)", keys=2, group=True)
    hits = {a: np.mean([r["proba"].argmax(axis=1) == k for r in select_runs(runs, a, alg)], axis=0) for a in ARCHS}
    best = min(ARCHS, key=lambda a: np.median(get_values(select_runs(runs, a, alg), "hist", "best_val")))
    if D["inputs"]["numeric"]:
        print_recognised_cases(D, te[y == k], hits[best][y == k] > 0.5, name, best)
    if D["rule"] is not None:
        col, value = D["rule"]
        sel, rare = (te[col] == value).to_numpy(), y == k
        print_table([{"rede": a, f"{col} = {value} (n = {(rare & sel).sum()})": mean_or_nan(h[rare & sel]),
                      f"restantes (n = {(rare & ~sel).sum()})": mean_or_nan(h[rare & ~sel])} for a, h in hits.items()],
                    f"Recall das redes nos casos '{name}'",
                    note=f"Só com a regra '{name} se {col} = {value}': precision {mean_or_nan(rare[sel]):.3f}, "
                         f"recall {sel[rare].mean():.3f}.")


def print_probabilities(P, runs, weighted, alg):
    """Probabilidade média dada à classe mais rara, com e sem pesos.

    No problema binário compara ainda os pesos com um limiar igual à frequência
    da classe positiva no treino, sem voltar a treinar.
    """
    y, k, prior = P["yte"], int(np.bincount(P["ytr"]).argmin()), P["ytr"].mean()
    rows, rows_t = [], []
    for a in ARCHS:
        plain = [r["proba"] for r in select_runs(runs, a, alg)]
        weigh = [r["proba"] for r in select_runs(weighted, a, alg)]
        for n, v in (("sem pesos", plain), ("com pesos", weigh)):
            rows.append({"rede": a, "variante": n, "todos os casos": np.mean(v, axis=0)[:, k].mean(),
                         f"só casos '{P['classes'][k]}'": np.mean([p[y == k, k] for p in v])})
        if P["task"] == "binary":
            for n, v, thr in (("sem pesos", plain, 0.5), ("sem pesos", plain, prior), ("com pesos", weigh, 0.5)):
                m = [compute_metrics(y, (p[:, 1] >= thr).astype(int), 2) for p in v]
                rows_t.append({"rede": a, "variante": n, "limiar": f"{thr:.3g}",
                               "precision": np.mean([q["precision"][1] for q in m]),
                               "recall": np.mean([q["recall"][1] for q in m]),
                               "AUC": np.mean([roc_auc(y, p[:, 1]) for p in v])})
    print_table(rows, f"Probabilidade média de '{P['classes'][k]}' no teste", keys=2, group=True)
    if rows_t:
        print_table(rows_t, f"Baixar o limiar para a frequência de '{P['classes'][1]}' no treino ({prior:.3f}) "
                            f"ou usar pesos", keys=2, group=True)


def report_imbalance(D, parts, P, plain, weighted, B, alg, cfg):
    """Tabelas e figura da perda normal e da ponderada (e dos dois limiares no binário)."""
    minority = [k for k in range(P["K"]) if k != np.bincount(P["ytr"]).argmax()]
    variants = [("sem pesos", plain, "m"), ("com pesos", weighted, "m")]
    if P["task"] == "binary":
        variants += [("sem pesos, limiar val.", plain, "m_thr"), ("com pesos, limiar val.", weighted, "m_thr")]
    cols = {"accuracy": "accuracy", "bal. acc.": "balanced_accuracy", "macro-F1": "macro_f1"}
    rows, means = [], {}
    for a in ARCHS:
        for name, runs, key in variants:
            R = select_runs(runs, a, alg)
            V = {n: get_values(R, key, k) for n, k in cols.items()}
            for k in minority:
                V["P " + P["classes"][k]] = get_values(R, key, "precision")[:, k]
                V["R " + P["classes"][k]] = get_values(R, key, "recall")[:, k]
            row = {"rede": a, "variante": name, **{n: format_mean_std(v) for n, v in V.items()}}
            if P["task"] == "binary":
                row["limiar"] = format_mean_std(get_values(R, "thr")) if key == "m_thr" else "0.5"
            rows.append(row)
            means[(a, name)] = {n: (v.mean(), v.std()) for n, v in V.items()}
    print_title(P["name"], f"estudo do desequilíbrio ({ALG_NAMES[alg]}, {len(cfg['seeds'])} runs, teste)")
    first = ["rede", "variante", *cols]
    print_table([{k: r[k] for k in first + ["limiar"] if k in r} for r in rows], "Métricas globais",
                keys=2, group=True)
    print_table([{k: r[k] for k in r if k not in first[2:] + ["limiar"]} for r in rows],
                "Classes minoritárias: precision (P) e recall (R)", keys=2, group=True)
    fig, axs = create_figure(1, 3, figsize=(16, 4.3), sharey=True)
    colors = ("#5B7FA6", "#E69F00", "#A9C1DB", "#F5D08A")
    for ax, a in zip(axs, ARCHS):
        for i, (name, _, _) in enumerate(variants):
            mm = means[(a, name)]
            w = 0.8 / len(variants)
            x = np.arange(len(mm)) + (i - (len(variants) - 1) / 2) * w
            ax.bar(x, [v[0] for v in mm.values()], w * 0.95, yerr=[v[1] for v in mm.values()], capsize=2,
                   color=colors[i], label=name)
        ax.set_xticks(range(len(mm)), list(mm), rotation=35, ha="right")
        ax.set_title(ARCH_NAMES[a])
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.3)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"{P['name']} - efeito dos pesos das classes ({ALG_NAMES[alg]}, teste, média ± desvio)")
    finish_figure(fig, f"{P['name'].lower()}_desequilibrio", cfg["fig_dir"])
    print_rare_class(D, parts, P, plain, weighted, B, alg)
    print_probabilities(P, plain, weighted, alg)


def run_excluded_experiment(D, parts, T, runs, alg, cfg):
    """Experiência opcional: rede A com as variáveis excluídas como entradas extra.

    Usa o learning rate já escolhido sem elas. Devolve [] se o dataset não tiver excluídas.
    """
    if not D["excluded"]:
        print_note(f"{D['name']}: não há variáveis excluídas, por isso esta experiência não se aplica.")
        return []
    label = "_".join(D["excluded"])
    P = build_data(D, parts, extra=tuple(D["excluded"]))
    R = run_final(P, T, cfg, algs=(alg,), archs=("A",), label=label)
    rows = []
    for name, r in (("sem " + label, select_runs(runs, "A", alg)), ("com " + label, R)):
        row = {"entradas": name, "accuracy": format_mean_std(get_values(r, "m", "accuracy")),
               "macro-F1": format_mean_std(get_values(r, "m", "macro_f1"))}
        if P["task"] == "binary":
            row.update({"AUC": format_mean_std(get_values(r, "auc")), "AP": format_mean_std(get_values(r, "ap")),
                        f"F1 {P['classes'][1]} (limiar val.)":
                            format_mean_std(get_values(r, "m_thr", "f1")[:, 1])})
        rows.append(row)
    print_title(D["name"], f"efeito de {label} (rede A, {ALG_NAMES[alg]}, teste)")
    print_table(rows)
    return R
