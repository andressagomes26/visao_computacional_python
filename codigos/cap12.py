# Código 12.1. Configuração e segmentação das moedas
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from skimage import data
from visao import mostrar


@dataclass(frozen=True)
class Config:
    mediana: int = 5                # lado do filtro de mediana
    fundo: int = 71                 # diâmetro do elemento do top-hat
    fechamento: int = 5             # diâmetro do fechamento final
    area_minima: int = 400          # área mínima de uma moeda, em pixels
    circularidade_minima: float = 0.70


def elipse(d):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def segmentar(img, cfg):
    """Devolve as imagens de cada etapa em um dicionário."""
    suave = cv2.medianBlur(img, cfg.mediana)
    realce = cv2.morphologyEx(suave, cv2.MORPH_TOPHAT, elipse(cfg.fundo))
    _, mascara = cv2.threshold(realce, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fechada = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE,
                               elipse(cfg.fechamento))
    contornos, _ = cv2.findContours(fechada, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    final = np.zeros_like(fechada)
    grandes = [c for c in contornos if cv2.contourArea(c) >= cfg.area_minima]
    cv2.drawContours(final, grandes, -1, 255, cv2.FILLED)
    return {"suave": suave, "realce": realce, "mascara": mascara,
            "final": final}


cfg = Config()
moedas = data.coins()
etapas = segmentar(moedas, cfg)
print("Entrada     :", moedas.shape, moedas.dtype)
for chave, valor in asdict(cfg).items():
    print(f"  {chave} = {valor}")
for nome, img in etapas.items():
    print(f"{nome:8s}: média = {img.mean():6.2f}, "
          f"objetos = {cv2.connectedComponents(img)[0] - 1:3d}"
          if nome in ("mascara", "final") else
          f"{nome:8s}: média = {img.mean():6.2f}")

mostrar([moedas] + list(etapas.values()),
        ["(a) Entrada", "(b) Mediana", "(c) Top-hat", "(d) Otsu",
         "(e) Máscara final"], "fig12_1.png")
# Código 12.2. Medição dos objetos e critério de aceitação
def medir(img, final, cfg):
    contornos, _ = cv2.findContours(final, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_NONE)
    objetos = []
    for c in contornos:
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        m = cv2.moments(c)
        mascara = np.zeros(img.shape, np.uint8)
        cv2.drawContours(mascara, [c], -1, 255, cv2.FILLED)
        circ = 4 * np.pi * area / per ** 2
        objetos.append({
            "x": m["m10"] / m["m00"], "y": m["m01"] / m["m00"],
            "diametro": np.sqrt(4 * area / np.pi),
            "circularidade": circ,
            "nivel_medio": cv2.mean(img, mascara)[0],
            "aceito": circ >= cfg.circularidade_minima})
    objetos.sort(key=lambda o: (round(o["y"] / 70), o["x"]))
    return objetos


objetos = medir(moedas, etapas["final"], cfg)
print("Nº     x      y   Diâmetro  Circular.  Nível  Situação")
for i, o in enumerate(objetos, 1):
    print(f"{i:2d}{o['x']:7.1f}{o['y']:7.1f}{o['diametro']:9.1f}"
          f"{o['circularidade']:11.3f}{o['nivel_medio']:8.1f}  "
          f"{'aceito' if o['aceito'] else 'rever'}")
diametros = np.array([o["diametro"] for o in objetos])
print(f"Total = {len(objetos)}, diâmetro médio = {diametros.mean():.1f} "
      f"± {diametros.std():.1f} pixels")
# Código 12.3. Relatório visual e exportação dos dados
import csv


def anotar(img, final, objetos):
    painel = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    painel = cv2.resize(painel, None, fx=2, fy=2,
                        interpolation=cv2.INTER_CUBIC)
    contornos, _ = cv2.findContours(
        cv2.resize(final, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(painel, contornos, -1, (230, 60, 30), 2)
    for i, o in enumerate(objetos, 1):
        pos = (int(2 * o["x"]) - 14, int(2 * o["y"]) + 8)
        for cor, esp in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
            cv2.putText(painel, str(i), pos, cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, cor, esp, cv2.LINE_AA)
    return painel


with open("moedas.csv", "w", newline="", encoding="utf-8") as arq:
    escritor = csv.DictWriter(arq, fieldnames=objetos[0].keys())
    escritor.writeheader()
    escritor.writerows({k: round(v, 2) if isinstance(v, float) else v
                        for k, v in o.items()} for o in objetos)
with open("moedas.csv", encoding="utf-8") as arq:
    for _ in range(4):
        print(arq.readline().strip())

mostrar([anotar(moedas, etapas["final"], objetos)],
        ["Objetos localizados e numerados"], "fig12_2.png",
        colunas=1, largura=7.0)
# Código 12.4. Ensaio de robustez da solução completa
import matplotlib.pyplot as plt


def degradar(img, tipo, nivel, semente=0):
    f = img.astype(np.float64)
    gerador = np.random.default_rng(semente)
    if tipo == "ruído":
        f = f + gerador.normal(0, nivel, f.shape)
    elif tipo == "borramento":
        f = cv2.GaussianBlur(f, (0, 0), nivel) if nivel > 0 else f
    elif tipo == "sombra":
        f = f * np.linspace(1, 1 - nivel, f.shape[1])[None, :]
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


centros = np.array([(o["x"], o["y"]) for o in objetos])


def localizadas(img, cfg, tolerancia=5.0):
    """Conta acertos em relação aos centros conferidos e excessos."""
    achados = medir(img, segmentar(img, cfg)["final"], cfg)
    if not achados:
        return 0, 0
    pos = np.array([(o["x"], o["y"]) for o in achados])
    d = np.linalg.norm(centros[:, None] - pos[None], axis=2)
    acertos = int((d.min(axis=1) <= tolerancia).sum())
    return acertos, len(achados) - acertos


ensaios = {"ruído": [0, 10, 20, 30, 40, 60],
           "borramento": [0, 1, 2, 3, 4, 6],
           "sombra": [0, 0.2, 0.4, 0.6, 0.8, 0.9]}
fig, eixos = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
for eixo, (tipo, niveis) in zip(eixos, ensaios.items()):
    pares = [localizadas(degradar(moedas, tipo, n), cfg) for n in niveis]
    print(f"{tipo:11s} níveis  : {niveis}")
    print(f"{'':11s} acertos : {[p[0] for p in pares]}")
    print(f"{'':11s} excessos: {[p[1] for p in pares]}")
    eixo.plot(niveis, [p[0] for p in pares], "o-", color="black")
    eixo.set_ylim(0, 26)
    eixo.set_xlabel(f"Nível de {tipo}")
eixos[0].set_ylabel("Moedas localizadas")
fig.tight_layout()
fig.savefig("fig12_3.png", dpi=200)
# Código 12.5. Testes automatizados da solução
def imagem_sintetica(centros, raio=24, forma=(300, 400)):
    img = np.full(forma, 50, np.uint8)
    for c in centros:
        cv2.circle(img, c, raio, 170, -1)
    return img


def teste_contagem():
    pos = [(60, 60), (200, 60), (330, 150), (100, 220)]
    img = imagem_sintetica(pos)
    assert len(medir(img, segmentar(img, cfg)["final"], cfg)) == len(pos)


def teste_diametro():
    img = imagem_sintetica([(200, 150)], raio=24)
    d = medir(img, segmentar(img, cfg)["final"], cfg)[0]["diametro"]
    assert abs(d - 48) <= 1.5, f"diâmetro medido {d:.1f}"


def teste_fotografia():
    assert len(medir(moedas, segmentar(moedas, cfg)["final"], cfg)) == 24


def teste_entrada_preservada():
    copia = moedas.copy()
    segmentar(moedas, cfg)
    assert np.array_equal(copia, moedas)


def teste_imagem_vazia():
    img = np.full((300, 400), 50, np.uint8)
    assert len(medir(img, segmentar(img, cfg)["final"], cfg)) == 0


for teste in [teste_contagem, teste_diametro, teste_fotografia,
              teste_entrada_preservada, teste_imagem_vazia]:
    try:
        teste()
        print(f"{teste.__name__:26s}: passou")
    except AssertionError as erro:
        print(f"{teste.__name__:26s}: FALHOU {erro}")
