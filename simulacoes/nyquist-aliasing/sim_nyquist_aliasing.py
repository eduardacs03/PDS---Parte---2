import os
import numpy as np
import matplotlib.pyplot as plt

PASTA_SAIDA = "../../resultados"
os.makedirs(PASTA_SAIDA, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY, C_TEAL, C_ORANGE, C_RED, C_GREEN = "#1B365D", "#006D77", "#D35400", "#C0392B", "#1E8449"

def style_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

fs = 100.0
N = 200
f1, A1 = 5.0, 1.0
f2, A2 = 15.0, 0.6

# --- Figura 7 (5.7): Teorema da amostragem e Nyquist ---
fig, ax = plt.subplots(figsize=(8.2, 2.7), dpi=300)
ax.axvspan(0, 15, color=C_GREEN, alpha=0.14, label="Banda do Sinal (0 a 15 Hz)")
ax.axvline(15, color=C_TEAL, lw=2, label="fmáx = 15 Hz")
ax.axvline(30, color=C_ORANGE, ls="--", lw=2, label="Taxa mínima de Nyquist (2·fmáx = 30 Hz)")
ax.axvline(50, color=C_NAVY, lw=2.2, label="Frequência de Nyquist (fN = fs/2 = 50 Hz)")
ax.axvline(100, color=C_RED, ls="-.", lw=2, label="Frequência de Amostragem (fs = 100 Hz)")
ax.set_xlim(0, 110)
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xlabel("Frequência (Hz)", fontsize=8.5)
ax.set_title("Verificação do Critério de Nyquist: fs = 100 Hz > 2·fmáx = 30 Hz", fontsize=9.5, fontweight="bold")
ax.legend(fontsize=7.4, loc="center right")
style_ax(ax, grid=False)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_07.png")
plt.close()

# --- Figura 8 (5.8): Aliasing ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 2.9), dpi=300)

t_ok = np.arange(N) / fs
x_ok = A1 * np.sin(2 * np.pi * f1 * t_ok) + A2 * np.sin(2 * np.pi * f2 * t_ok)
f_ok = np.fft.rfftfreq(N, 1 / fs)
mag_ok = (2.0 / N) * np.abs(np.fft.rfft(x_ok))

ax1.stem(f_ok, mag_ok, linefmt=C_GREEN, markerfmt="o", basefmt="k-")
ax1.set_xlim(0, 25)
ax1.set_ylim(0, 1.15)
ax1.set_title("Amostragem Adequada (fs = 100 Hz)", fontsize=9.2, fontweight="bold")
ax1.set_xlabel("Frequência (Hz)", fontsize=8)
ax1.set_ylabel("Amplitude", fontsize=8)
style_ax(ax1)

# Subamostragem: fs_sub = 20 Hz (fN = 10 Hz -> 15 Hz dobra para |20 - 15| = 5 Hz)
fs_sub = 20.0
t_sub = np.arange(40) / fs_sub
x_sub = A1 * np.sin(2 * np.pi * f1 * t_sub) + A2 * np.sin(2 * np.pi * f2 * t_sub)
f_sub = np.fft.rfftfreq(len(t_sub), 1 / fs_sub)
mag_sub = (2.0 / len(t_sub)) * np.abs(np.fft.rfft(x_sub))

ax2.stem(f_sub, mag_sub, linefmt=C_RED, markerfmt="o", basefmt="k-")
ax2.set_xlim(0, 12)
ax2.set_ylim(0, 1.15)
ax2.annotate("15 Hz sofreu aliasing\npara 5 Hz (sobreposição!)", xy=(5.0, 0.42), xytext=(5.5, 0.78),
             arrowprops=dict(arrowstyle="->", color=C_RED), fontsize=7.5, fontweight="bold", color=C_RED)
ax2.set_title("Subamostragem com Aliasing (fs = 20 Hz < 30 Hz)", fontsize=9.2, fontweight="bold")
ax2.set_xlabel("Frequência (Hz)", fontsize=8)
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_08.png")
plt.close()
print("Simulação Nyquist/Aliasing concluída: fig_5_07.png e fig_5_08.png geradas.")
