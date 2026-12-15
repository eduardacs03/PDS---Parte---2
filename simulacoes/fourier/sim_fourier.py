import os
import numpy as np
import matplotlib.pyplot as plt

PASTA_SAIDA = "../../resultados"
os.makedirs(PASTA_SAIDA, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY, C_TEAL, C_ORANGE, C_GRAY = "#1B365D", "#006D77", "#D35400", "#64748B"

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

# Parâmetros do sinal
fs = 100.0
f1, A1 = 5.0, 1.0
f2, A2 = 15.0, 0.6
th = np.linspace(0, 2 * np.pi, 400)

# --- Figura 1 (5.1): Frequência e exponenciais complexas ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.1), dpi=300)
t_zoom = np.linspace(0, 0.4, 400)
c1 = A1 * np.sin(2 * np.pi * f1 * t_zoom)
c2 = A2 * np.sin(2 * np.pi * f2 * t_zoom)

ax1.plot(t_zoom, c1 + c2, color=C_NAVY, lw=2, label="Sinal composto x(t)")
ax1.plot(t_zoom, c1, "--", color=C_TEAL, lw=1.4, label="Componente 5 Hz (A=1,0)")
ax1.plot(t_zoom, c2, ":", color=C_ORANGE, lw=1.6, label="Componente 15 Hz (A=0,6)")
ax1.set_title("Componentes Senoidais no Tempo", fontsize=9.5, fontweight="bold")
ax1.set_xlabel("Tempo (s)", fontsize=8.5)
ax1.set_ylabel("Amplitude", fontsize=8.5)
ax1.legend(fontsize=7.3, loc="upper right")
style_ax(ax1)

ax2.plot(np.cos(th), np.sin(th), "--", color=C_GRAY, lw=1.0)
ax2.plot(0.6 * np.cos(th), 0.6 * np.sin(th), "--", color=C_GRAY, lw=0.9)
ang1, ang2 = 0.2 * np.pi, 0.6 * np.pi
ax2.annotate("", xy=(np.cos(ang1), np.sin(ang1)), xytext=(0, 0),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=2.2))
ax2.annotate("", xy=(0.6 * np.cos(ang2), 0.6 * np.sin(ang2)), xytext=(0, 0),
             arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=2.2))
ax2.text(0.45, 0.88, r"$e^{j\omega_1 n}$ (5 Hz)", color=C_TEAL, fontsize=8, fontweight="bold")
ax2.text(-0.98, 0.62, r"$0,6e^{j\omega_2 n}$ (15 Hz)", color=C_ORANGE, fontsize=8, fontweight="bold")
ax2.axhline(0, color="k", lw=0.8)
ax2.axvline(0, color="k", lw=0.8)
ax2.set_aspect("equal")
ax2.set_xlim(-1.25, 1.25)
ax2.set_ylim(-1.25, 1.25)
ax2.set_title("Fasores no Plano Complexo", fontsize=9.5, fontweight="bold")
ax2.set_xlabel("Parte Real", fontsize=8.5)
ax2.set_ylabel("Parte Imaginária", fontsize=8.5)
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_01.png")
plt.close()

# --- Figura 2 (5.2): DTFT ---
fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
w_dtft = np.linspace(-3 * np.pi, 3 * np.pi, 2400)
n_idx = np.arange(40)
x_short = A1 * np.sin(0.1 * np.pi * n_idx) + A2 * np.sin(0.3 * np.pi * n_idx)
X_dtft = np.abs(np.sum(x_short[:, None] * np.exp(-1j * n_idx[:, None] * w_dtft[None, :]), axis=0))

ax.axvspan(-np.pi, np.pi, color=C_TEAL, alpha=0.09, label=r"Intervalo Fundamental $[-\pi, \pi]$")
ax.plot(w_dtft, X_dtft, color=C_NAVY, lw=1.8, label=r"$|X(e^{j\omega})|$ (Periódico em $2\pi$)")
for k_pi in [-3, -2, -1, 0, 1, 2, 3]:
    ax.axvline(k_pi * np.pi, color=C_GRAY, ls=":", lw=0.9)
ax.set_xticks([-3 * np.pi, -2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi, 3 * np.pi])
ax.set_xticklabels([r"$-3\pi$", r"$-2\pi$", r"$-\pi$", "0", r"$\pi$", r"$2\pi$", r"$3\pi$"])
ax.set_title("DTFT da Sequência Discreta e Periodicidade em 2π", fontsize=9.5, fontweight="bold")
ax.set_xlabel(r"Frequência Angular $\omega$ (rad/amostra)", fontsize=8.5)
ax.set_ylabel(r"$|X(e^{j\omega})|$", fontsize=8.5)
ax.legend(fontsize=8, loc="upper right")
style_ax(ax)

plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_02.png")
plt.close()
print("Simulação Fourier concluída: fig_5_01.png e fig_5_02.png geradas.")
