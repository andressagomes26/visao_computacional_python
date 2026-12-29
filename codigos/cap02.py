# Código 2.1. Tabelas de consulta para negativo, logaritmo e gama
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
from visao import carregar_xicara, mostrar

imagem = carregar_xicara()
r = np.arange(256, dtype=np.float64)


def para_uint8(valores):
    return np.clip(np.rint(valores), 0, 255).astype(np.uint8)


tabelas = {
    "negativo": para_uint8(255 - r),
    "logaritmo": para_uint8(255 / np.log(256) * np.log(1 + r)),
    "gama 0,4": para_uint8(255 * (r / 255) ** 0.4),
    "gama 2,5": para_uint8(255 * (r / 255) ** 2.5),
}

print("Entrada r    :", [0, 32, 64, 128, 192, 255])
saidas = [imagem]
for nome, tabela in tabelas.items():
    print(f"{nome:13s}:", [int(tabela[v]) for v in [0, 32, 64, 128, 192, 255]])
    saidas.append(cv2.LUT(imagem, tabela))

fig, eixo = plt.subplots(figsize=(6.6, 3.8))
for (nome, tabela), estilo in zip(tabelas.items(), ["-", "--", "-.", ":"]):
    eixo.plot(r, tabela, estilo, color="black", label=nome)
eixo.set_xlabel("Nível de entrada r")
eixo.set_ylabel("Nível de saída s")
eixo.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
fig.tight_layout()
fig.savefig("fig2_1.png", dpi=200)

mostrar(saidas,
        ["(a) Original", "(b) Negativo", "(c) Logaritmo", "(d) Gama 0,4",
         "(e) Gama 2,5"], "fig2_2.png")
# Código 2.2. Alargamento de contraste por percentis
baixo = para_uint8(imagem * 0.30 + 90)
baixo[0, 0], baixo[0, 1] = 0, 255          # dois pixels defeituosos


def alargar(img, p_inf, p_sup):
    r1, r2 = np.percentile(img, [p_inf, p_sup])
    return para_uint8((img.astype(np.float64) - r1) * 255 / (r2 - r1)), r1, r2


minmax, a1, a2 = alargar(baixo, 0, 100)
robusto, b1, b2 = alargar(baixo, 1, 99)

for nome, img in [("Baixo contraste", baixo), ("Mínimo e máximo", minmax),
                  ("Percentis 1 e 99", robusto)]:
    print(f"{nome:17s}: média = {img.mean():6.2f}, desvio = {img.std():5.2f}")
print(f"Limites pelo mínimo e máximo: {a1:.0f} e {a2:.0f}")
print(f"Limites pelos percentis     : {b1:.0f} e {b2:.0f}")

mostrar([baixo, minmax, robusto],
        ["(a) Baixo contraste", "(b) Mínimo e máximo",
         "(c) Percentis 1 e 99"], "fig2_3.png")
# Código 2.3. Equalização de histograma implementada a partir da definição
def equalizar(img):
    hist = np.bincount(img.ravel(), minlength=256)
    acumulado = np.cumsum(hist)
    cdf_min = acumulado[acumulado > 0][0]
    tabela = para_uint8((acumulado - cdf_min) * 255.0 /
                        (img.size - cdf_min))
    return tabela[img]


def entropia(img):
    p = np.bincount(img.ravel(), minlength=256) / img.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


propria = equalizar(baixo)
opencv = cv2.equalizeHist(baixo)
print("Maior diferença para o OpenCV:",
      int(np.abs(propria.astype(int) - opencv).max()))
for nome, img in [("Entrada", baixo), ("Equalizada", propria)]:
    print(f"{nome:10s}: níveis = {len(np.unique(img)):3d}, "
          f"desvio = {img.std():5.2f}, entropia = {entropia(img):.3f} bits")

fig, eixos = plt.subplots(2, 2, figsize=(8.0, 6.2))
for j, (img, titulo) in enumerate([(baixo, "(a) Entrada"),
                                   (propria, "(b) Equalizada")]):
    eixos[0, j].imshow(img, cmap="gray", vmin=0, vmax=255)
    eixos[0, j].set_title(titulo, fontsize=10)
    eixos[0, j].axis("off")
    eixos[1, j].hist(img.ravel(), bins=256, range=(0, 256), color="black")
    eixos[1, j].set_xlabel("Nível de cinza")
    eixos[1, j].set_ylabel("Número de pixels")
fig.tight_layout()
fig.savefig("fig2_4.png", dpi=200)
# Código 2.4. Especificação de histograma a partir de uma imagem de referência
from skimage.exposure import match_histograms

referencia = cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2GRAY)


def especificar(origem, alvo):
    h_o = np.bincount(origem.ravel(), minlength=256)
    h_a = np.bincount(alvo.ravel(), minlength=256)
    cdf_o = np.cumsum(h_o) / origem.size
    cdf_a = np.cumsum(h_a) / alvo.size
    tabela = np.interp(cdf_o, cdf_a, np.arange(256))
    return para_uint8(tabela)[origem]


casada = especificar(imagem, referencia)
pronta = match_histograms(imagem, referencia)

for nome, img in [("Origem", imagem), ("Referência", referencia),
                  ("Resultado", casada), ("scikit-image", pronta)]:
    print(f"{nome:12s}: média = {img.mean():6.2f}, desvio = {img.std():5.2f}")

quadro = cv2.resize(referencia, (384, 255))
quadro = cv2.copyMakeBorder(quadro, 64, 65, 0, 0, cv2.BORDER_CONSTANT,
                            value=255)
mostrar([imagem, quadro, casada],
        ["(a) Origem", "(b) Referência", "(c) Resultado"], "fig2_5.png")
# Código 2.5. Correção de iluminação desigual
def pagina_sintetica():
    """Gera uma página de texto e a mesma página com luz desigual."""
    pagina = np.full((360, 560), 235, np.uint8)
    frases = ["Visao computacional com Python", "Amostragem e quantizacao",
              "Histogramas e contraste", "Filtragem espacial",
              "Dominio da frequencia", "Segmentacao de imagens"]
    for i, frase in enumerate(frases):
        cv2.putText(pagina, frase, (25, 55 + 52 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, 40, 2, cv2.LINE_AA)
    y, x = np.mgrid[0:360, 0:560]
    luz = 0.25 + 0.75 * np.exp(-((x - 60) ** 2 + (y - 40) ** 2) / 1.1e5)
    return pagina, para_uint8(pagina * luz)


pagina, desigual = pagina_sintetica()

fundo = cv2.morphologyEx(desigual, cv2.MORPH_CLOSE, np.ones((25, 25)))
fundo = cv2.GaussianBlur(fundo, (0, 0), 15)
corrigida = para_uint8(desigual.astype(np.float64) / fundo * 235)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(desigual)


def variacao_do_fundo(img):
    """Desvio padrão do nível de fundo medido em blocos de 40 pixels."""
    blocos = [np.percentile(img[i:i + 40, j:j + 40], 90)
              for i in range(0, 360, 40) for j in range(0, 560, 40)]
    return np.std(blocos)


for nome, img in [("Página ideal", pagina), ("Luz desigual", desigual),
                  ("Equalização", cv2.equalizeHist(desigual)),
                  ("CLAHE", clahe), ("Divisão pelo fundo", corrigida)]:
    print(f"{nome:19s}: variação do fundo = {variacao_do_fundo(img):5.2f}")

mostrar([desigual, cv2.equalizeHist(desigual), clahe, corrigida],
        ["(a) Luz desigual", "(b) Equalização global", "(c) CLAHE",
         "(d) Divisão pelo fundo"], "fig2_6.png", colunas=2)
