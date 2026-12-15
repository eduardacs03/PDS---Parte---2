import os
import numpy as np
import matplotlib.pyplot as plt

PASTA_SAIDA = "../../resultados"
os.makedirs(PASTA_SAIDA, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY, C_ORANGE, C_GREEN = "#1B365D", "#D35400", "#1E8449"

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

fs = 100.0
Ts = 1.0 / fs
N = 200
t = np.arange(N) / fs

# Sinal com componente não-coerente (5,3 Hz) para evidenciar vazamento espectral
x_leak = np.sin(2 * np.pi * 5.3 * t) + 0.6 * np.sin(2 * np.pi * 15.0 * t)
w_rect = np.ones(N)
w_hann = np.hanning(N)
w_hamm = np.hamming(N)

# --- Figura 9 (5.9): Janelamento e vazamento espectral ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 2.9), dpi=300)

ax1.plot(w_rect, color=C_NAVY, lw=1.8, label="Retangular")
ax1.plot(w_hann, color=C_ORANGE, lw=1.8, label="Hann")
ax1.plot(w_hamm, color=C_GREEN, lw=1.8, label="Hamming")
ax1.set_title("Funções de Janela (N = 200)", fontsize=9.2, fontweight="bold")
ax1.set_xlabel("Amostra n", fontsize=8)
ax1.set_ylabel("Amplitude w[n]", fontsize=8)
ax1.legend(fontsize=7.5)
style_ax(ax1)

N_zp = 2048
f_zp = np.fft.rfftfreq(N_zp, Ts)
for w_arr, col, lbl in [(w_rect, C_NAVY, "Retangular"), (w_hann, C_ORANGE, "Hann"), (w_hamm, C_GREEN, "Hamming")]:
    spec_db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(x_leak * w_arr, n=N_zp)) / (np.sum(w_arr) / 2), 1e-5))
    ax2.plot(f_zp, spec_db, color=col, lw=1.4, label=lbl)

ax2.set_xlim(0, 30)
ax2.set_ylim(-75, 5)
ax2.set_title("Espectro com Vazamento Espectral (dB)", fontsize=9.2, fontweight="bold")
ax2.set_xlabel("Frequência (Hz)", fontsize=8)
ax2.set_ylabel("Magnitude (dB)", fontsize=8)
ax2.legend(fontsize=7.2)
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_09.png")
plt.close()
print("Simulação Janelamento concluída: fig_5_09.png gerada.")
