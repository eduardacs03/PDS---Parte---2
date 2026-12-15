import os
import numpy as np
import matplotlib.pyplot as plt

PASTA_SAIDA = "../../resultados"
os.makedirs(PASTA_SAIDA, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY, C_TEAL, C_ORANGE = "#1B365D", "#006D77", "#D35400"

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

fs = 100.0
Ts = 1.0 / fs
N = 200
f1, A1 = 5.0, 1.0
f2, A2 = 15.0, 0.6

t = np.arange(N) / fs
x = A1 * np.sin(2 * np.pi * f1 * t) + A2 * np.sin(2 * np.pi * f2 * t)

# --- Figura 3 (5.3): DFT Direta ---
def dft_direta(seq):
    N_len = len(seq)
    n_vec = np.arange(N_len)
    k_vec = n_vec.reshape((N_len, 1))
    W = np.exp(-2j * np.pi * k_vec * n_vec / N_len)
    return np.dot(W, seq)

X_dft = dft_direta(x)
freqs = np.fft.fftfreq(N, Ts)[:N // 2]
mag_dft = (2.0 / N) * np.abs(X_dft[:N // 2])

fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
ax.stem(freqs, mag_dft, linefmt=C_NAVY, markerfmt="o", basefmt="k-")
ax.set_xlim(0, 30)
ax.set_ylim(0, 1.18)
ax.annotate("Pico em 5,0 Hz\n(A = 1,0)", xy=(5.0, 1.0), xytext=(7.2, 0.92),
            arrowprops=dict(arrowstyle="->", color=C_TEAL), fontsize=8, fontweight="bold", color=C_TEAL)
ax.annotate("Pico em 15,0 Hz\n(A = 0,6)", xy=(15.0, 0.6), xytext=(17.2, 0.65),
            arrowprops=dict(arrowstyle="->", color=C_ORANGE), fontsize=8, fontweight="bold", color=C_ORANGE)
ax.set_title("Espectro de Amplitude Obtido pela DFT Direta (fs = 100 Hz, N = 200)", fontsize=9.5, fontweight="bold")
ax.set_xlabel("Frequência (Hz)", fontsize=8.5)
ax.set_ylabel("Amplitude |X[k]|", fontsize=8.5)
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_03.png")
plt.close()

# --- Figura 4 (5.4): FFT vs DFT ---
X_fft = np.fft.fft(x)
mag_fft = (2.0 / N) * np.abs(X_fft[:N // 2])
erro_max = np.max(np.abs(mag_dft - mag_fft))

fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
ax.plot(freqs, mag_dft, "o", markersize=5.5, color=C_NAVY, label="DFT Direta")
ax.plot(freqs, mag_fft, "--", lw=1.8, color=C_ORANGE, label=f"FFT (Erro máx = {erro_max:.1e})")
ax.set_xlim(0, 30)
ax.set_ylim(0, 1.18)
ax.set_title("Equivalência Espectral entre DFT Direta e Algoritmo FFT", fontsize=9.5, fontweight="bold")
ax.set_xlabel("Frequência (Hz)", fontsize=8.5)
ax.set_ylabel("Amplitude", fontsize=8.5)
ax.legend(fontsize=8, loc="upper right")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_04.png")
plt.close()

# --- Figura 5 (5.5): Resolução espectral ---
fig, axs = plt.subplots(1, 3, figsize=(8.5, 2.7), dpi=300)
for idx, (N_res, dur) in enumerate([(50, "0,5 s"), (100, "1,0 s"), (200, "2,0 s")]):
    t_r = np.arange(N_res) / fs
    x_r = A1 * np.sin(2 * np.pi * 5.0 * t_r) + A2 * np.sin(2 * np.pi * 6.5 * t_r)
    mag_r = (2.0 / N_res) * np.abs(np.fft.rfft(x_r))
    f_r = np.fft.rfftfreq(N_res, Ts)
    df_r = fs / N_res
    axs[idx].plot(f_r, mag_r, "-o", markersize=3, color=C_NAVY, lw=1.4)
    axs[idx].set_xlim(0, 15)
    axs[idx].set_title(f"N={N_res} ({dur})\nΔf = {df_r:.2f} Hz", fontsize=8.5, fontweight="bold")
    axs[idx].set_xlabel("Frequência (Hz)", fontsize=8)
    if idx == 0:
        axs[idx].set_ylabel("Amplitude", fontsize=8)
    style_ax(axs[idx])
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_05.png")
plt.close()

# --- Figura 6 (5.6): Frequência normalizada ---
fig, ax = plt.subplots(figsize=(8.4, 2.6), dpi=300)
ax.axhline(0, color=C_NAVY, lw=2.2)
pts_f = ["0 Hz", "5 Hz", "15 Hz", "50 Hz (Nyquist)", "100 Hz (fs)"]
pts_fn = ["0,00", "0,05", "0,15", "0,50", "1,00"]
pts_w = ["0", "0,1π rad", "0,3π rad", "π rad", "2π rad"]
pts_x = [0.0, 0.18, 0.38, 0.70, 1.0]

for fp, fnp, wp, xp in zip(pts_f, pts_fn, pts_w, pts_x):
    col_pt = C_ORANGE if fp in ["5 Hz", "15 Hz"] else C_NAVY
    ax.plot(xp, 0, "o", markersize=8.5, color=col_pt)
    ax.text(xp, 0.25, fp, ha="center", fontsize=8, fontweight="bold", color=col_pt)
    ax.text(xp, -0.42, f"f̂ = {fnp}\n(ω = {wp})", ha="center", fontsize=7.5, color=C_TEAL)

ax.set_xlim(-0.08, 1.08)
ax.set_ylim(-0.75, 0.62)
ax.axis("off")
ax.set_title("Mapeamento das Frequências Físicas (5 Hz e 15 Hz) em Frequências Normalizadas (fs = 100 Hz)", fontsize=9.2, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_06.png")
plt.close()
print("Simulação DFT/FFT concluída: fig_5_03.png a fig_5_06.png geradas.")
