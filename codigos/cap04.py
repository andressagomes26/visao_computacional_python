# Código 4.1. Transformada de Fourier de um padrão senoidal
import cv2
import numpy as np
import matplotlib.pyplot as plt
from visao import carregar_xicara, mostrar, psnr

N = 128
y, x = np.mgrid[0:N, 0:N]
onda = 100 + 50 * np.cos(2 * np.pi * (10 * x + 4 * y) / N)

F = np.fft.fft2(onda)
print("Componente DC / número de pixels:", round(F[0, 0].real / onda.size, 4))

modulo = np.abs(F) / onda.size
modulo[0, 0] = 0
for v, u in np.argwhere(modulo > 1):
    fv, fu = np.fft.fftfreq(N)[v] * N, np.fft.fftfreq(N)[u] * N
    print(f"Pico em ({v}, {u}): {fv:.0f} e {fu:.0f} ciclos por imagem em "
          f"v e u, módulo = {modulo[v, u]:.2f}")

centrado = np.fft.fftshift(modulo)
print("Posição dos picos após fftshift:",
      [tuple(int(i) for i in p) for p in np.argwhere(centrado > 1)])
# Código 4.2. Espectro centralizado e distribuição de energia
imagem = carregar_xicara().astype(np.float64)
M, L = imagem.shape
F = np.fft.fftshift(np.fft.fft2(imagem))
espectro = np.log1p(np.abs(F))

v, u = np.mgrid[-M // 2:M // 2, -L // 2:L // 2]
D = np.hypot(u, v)

volta = np.fft.ifft2(np.fft.ifftshift(F))
print(f"Erro máximo da ida e volta : {np.abs(volta.real - imagem).max():.1e}")
print(f"Maior parte imaginária     : {np.abs(volta.imag).max():.1e}")

energia = np.abs(F) ** 2
sem_dc = energia.sum() - energia[M // 2, L // 2]
for raio in [5, 15, 30, 60, 120]:
    dentro = energia[D <= raio].sum() - energia[M // 2, L // 2]
    print(f"Raio {raio:3d}: {100 * (D <= raio).mean():5.2f}% dos coeficientes, "
          f"{100 * dentro / sem_dc:5.2f}% da energia sem DC")

mostrar([imagem.astype(np.uint8), np.log1p(np.abs(np.fft.ifftshift(F))),
         espectro],
        ["(a) Imagem", "(b) Espectro sem deslocamento",
         "(c) Espectro centralizado"], "fig4_1.png")
# Código 4.3. Teorema da convolução verificado numericamente
nucleo = cv2.getGaussianKernel(21, 3.0)
nucleo = nucleo @ nucleo.T

# núcleo do tamanho da imagem com o centro levado para a origem
ampliado = np.zeros_like(imagem)
ampliado[:21, :21] = nucleo
ampliado = np.roll(ampliado, (-10, -10), axis=(0, 1))
via_fft = np.fft.ifft2(np.fft.fft2(imagem) * np.fft.fft2(ampliado)).real

circular = cv2.copyMakeBorder(imagem, 10, 10, 10, 10, cv2.BORDER_WRAP)
via_espaco = cv2.filter2D(circular, -1, nucleo)[10:-10, 10:-10]
refletida = cv2.filter2D(imagem, -1, nucleo)

print(f"FFT x espaço com borda circular : "
      f"{np.abs(via_fft - via_espaco).max():.1e}")
print(f"FFT x espaço com borda refletida: "
      f"{np.abs(via_fft - refletida).max():.1f}")
print(f"Mesma comparação sem as bordas  : "
      f"{np.abs(via_fft - refletida)[10:-10, 10:-10].max():.1e}")
# Código 4.4. Filtros passa-baixa e passa-alta ideal, Butterworth e gaussiano
def filtrar(img, H):
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.fft.ifft2(np.fft.ifftshift(F * H)).real


D0 = 30
passa_baixa = {
    "Ideal": (D <= D0).astype(np.float64),
    "Butterworth n=2": 1 / (1 + (D / D0) ** 4),
    "Gaussiano": np.exp(-D ** 2 / (2 * D0 ** 2)),
}

degrau = np.zeros((M, L))
degrau[:, L // 4:3 * L // 4] = 200.0
baixas, altas = [], []
for nome, H in passa_baixa.items():
    g = filtrar(degrau, H)
    print(f"{nome:16s}: sobrelevação no degrau = "
          f"{100 * (g.max() - 200) / 200:5.2f}%, H na distância D0 = "
          f"{H[M // 2, L // 2 + D0]:.3f}")
    baixas.append(np.clip(filtrar(imagem, H), 0, 255).astype(np.uint8))
    altas.append(np.clip(np.abs(filtrar(imagem, 1 - H)) * 3, 0, 255)
                 .astype(np.uint8))

mostrar(baixas + altas,
        ["(a) Passa-baixa ideal", "(b) Passa-baixa Butterworth",
         "(c) Passa-baixa gaussiano", "(d) Passa-alta ideal",
         "(e) Passa-alta Butterworth", "(f) Passa-alta gaussiano"],
        "fig4_2.png")
# Código 4.5. Remoção de ruído periódico com filtro rejeita-notch
linhas, colunas = np.mgrid[0:M, 0:L]
interferencia = 30 * np.sin(2 * np.pi * (40 * colunas + 25 * linhas) / M)
corrompida = imagem + interferencia

Fc = np.fft.fftshift(np.fft.fft2(corrompida))
mag = np.log1p(np.abs(Fc))
fundo = cv2.medianBlur(mag.astype(np.float32), 5)
destaque = (mag - fundo) * (D > 20)
picos = [np.unravel_index(i, mag.shape)
         for i in np.argsort(destaque.ravel())[::-1][:2]]
print("Picos detectados (v, u) relativos ao centro:",
      [(int(p[0]) - M // 2, int(p[1]) - L // 2) for p in picos])

H = np.ones((M, L))
for pv, pu in picos:
    d = np.hypot(v - (pv - M // 2), u - (pu - L // 2))
    H *= 1 - np.exp(-d ** 2 / (2 * 4.0 ** 2))
restaurada = filtrar(corrompida, H)
media = cv2.blur(corrompida, (9, 9))

print(f"PSNR corrompida       : {psnr(imagem, corrompida):.2f} dB")
print(f"PSNR média 9 x 9      : {psnr(imagem, media):.2f} dB")
print(f"PSNR rejeita-notch    : {psnr(imagem, restaurada):.2f} dB")


def ajustar(img):
    return np.clip(img, 0, 255).astype(np.uint8)


centro = mag[M // 2 - 64:M // 2 + 64, L // 2 - 64:L // 2 + 64]
mostrar([ajustar(corrompida), centro, ajustar(restaurada)],
        ["(a) Interferência periódica", "(b) Centro do espectro",
         "(c) Rejeita-notch"], "fig4_3.png")
# Código 4.6. Aliasing na redução de uma imagem com altas frequências
n = 512
yy, xx = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
placa = 127.5 * (1 + np.cos(np.pi * (xx ** 2 + yy ** 2) / n))

fator = 4
direta = placa[::fator, ::fator]
suave = cv2.GaussianBlur(placa, (0, 0), 0.5 * fator)[::fator, ::fator]
area = cv2.resize(placa, None, fx=1 / fator, fy=1 / fator,
                  interpolation=cv2.INTER_AREA)

borda = (np.hypot(xx, yy) > 200)[::fator, ::fator]
print("Frequência de Nyquist após a redução: "
      f"{1 / (2 * fator):.3f} ciclos por pixel original")
print("Raio em que a placa atinge esse limite:", n // (2 * fator), "pixels")
for nome, img in [("Descarte de pixels", direta),
                  ("Gaussiano + descarte", suave), ("INTER_AREA", area)]:
    print(f"{nome:21s}: desvio padrão além do raio 200 = "
          f"{img[borda].std():6.2f}")

mostrar([ajustar(placa), ajustar(direta), ajustar(suave)],
        ["(a) Placa de zonas 512 x 512", "(b) Descarte de pixels",
         "(c) Gaussiano antes do descarte"], "fig4_4.png")
