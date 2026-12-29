"""visao.py: funções de apoio usadas em todos os capítulos."""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data


def carregar_xicara():
    """Recorte de 384 x 384 pixels da imagem coffee em tons de cinza."""
    cinza = cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2GRAY)
    return cinza[8:392, 80:464].copy()


def mostrar(imagens, titulos, arquivo, colunas=3, largura=9.0):
    """Exibe imagens em grade e salva a figura em disco."""
    linhas = int(np.ceil(len(imagens) / colunas))
    h, w = imagens[0].shape[:2]
    altura = (largura / colunas * h / w + 0.35) * linhas
    fig, eixos = plt.subplots(linhas, colunas, squeeze=False,
                              figsize=(largura, altura))
    for eixo in eixos.ravel():
        eixo.axis("off")
    for eixo, img, titulo in zip(eixos.ravel(), imagens, titulos):
        if img.dtype == np.uint8:
            eixo.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            eixo.imshow(img, cmap="gray")
        eixo.set_title(titulo, fontsize=12)
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200)
    plt.show()


def psnr(referencia, imagem):
    """Relação sinal-ruído de pico, em dB, para imagens de 8 bits."""
    erro = referencia.astype(np.float64) - imagem.astype(np.float64)
    return 10 * np.log10(255.0 ** 2 / np.mean(erro ** 2))


def iou(mascara_a, mascara_b):
    """Interseção sobre união entre duas máscaras binárias."""
    a, b = mascara_a > 0, mascara_b > 0
    return np.logical_and(a, b).sum() / np.logical_or(a, b).sum()
