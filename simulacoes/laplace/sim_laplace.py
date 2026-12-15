import os
import numpy as np
import matplotlib.pyplot as plt

PASTA_SAIDA = "../../resultados"
os.makedirs(PASTA_SAIDA, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY, C_TEAL, C_ORANGE, C_GREEN, C_GRAY = "#1B365D", "#006D77", "#D35400", "#1E8449", "#64748B"

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

# Sistema contínuo: H(s) = 1 / (0,05s + 1) = 20 / (s + 20)
tau = 0.05
sp = -1.0 / tau  # -20 s^-1
tc = np.linspace(0, 0.5, 500)

# --- Figura 10 (5.10): Resposta impulsiva contínua ---
fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
h_t = 20.0 * np.exp(sp * tc)
ax.plot(tc, h_t, color=C_NAVY, lw=2.2, label=r"$h(t) = \mathcal{L}^{-1}\{H(s)\} = 20e^{-20t}u(t)$")
ax.axvline(tau, color=C_ORANGE, ls="--", lw=1.5, label=r"Constante de tempo $\tau = 0,05\text{ s}$")
ax.set_title("Resposta Temporal Impulsiva do Sistema Contínuo H(s) = 20 / (s + 20)", fontsize=9.5, fontweight="bold")
ax.set_xlabel("Tempo t (s)", fontsize=8.5)
ax.set_ylabel("Amplitude h(t)", fontsize=8.5)
ax.legend(fontsize=8, loc="upper right")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_10.png")
plt.close()

# --- Figura 11 (5.11): Resposta ao degrau contínuo ---
fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
y_step_c = 1.0 - np.exp(sp * tc)
ax.plot(tc, np.ones_like(tc), "--", color=C_GRAY, lw=1.3, label="Entrada Degrau u(t)")
ax.plot(tc, y_step_c, color=C_TEAL, lw=2.2, label=r"Saída $y(t) = 1 - e^{-20t}$")
ax.plot(tau, 1 - np.exp(-1), "o", color=C_ORANGE, markersize=7)
ax.annotate("63,2% em τ = 0,05 s", xy=(tau, 0.632), xytext=(0.11, 0.52),
            arrowprops=dict(arrowstyle="->", color=C_ORANGE), fontsize=8, fontweight="bold", color=C_ORANGE)
ax.set_title("Resposta ao Degrau Unitário do Sistema Contínuo", fontsize=9.5, fontweight="bold")
ax.set_xlabel("Tempo t (s)", fontsize=8.5)
ax.set_ylabel("Amplitude y(t)", fontsize=8.5)
ax.legend(fontsize=8, loc="lower right")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_11.png")
plt.close()

# --- Figura 12 (5.12): Polos e estabilidade no plano-s ---
fig, ax = plt.subplots(figsize=(7.8, 2.9), dpi=300)
ax.axvspan(-28, 0, color=C_GREEN, alpha=0.11, label=r"Semiplano Esquerdo Estável ($\operatorname{Re}(s) < 0$)")
ax.axvline(0, color="k", lw=1.3)
ax.axhline(0, color="k", lw=1.1)
ax.scatter([sp], [0], marker="x", s=120, color=C_NAVY, lw=2.5, zorder=5, label=r"Polo do Sistema: $s_p = -20\text{ s}^{-1}$")
ax.set_xlim(-28, 6)
ax.set_ylim(-6, 6)
ax.set_title("Localização do Polo no Plano-s e Estabilidade BIBO", fontsize=9.5, fontweight="bold")
ax.set_xlabel(r"Parte Real $\sigma = \operatorname{Re}(s)$", fontsize=8.5)
ax.set_ylabel(r"Parte Imaginária $j\omega = \operatorname{Im}(s)$", fontsize=8.5)
ax.legend(fontsize=8, loc="upper left")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_12.png")
plt.close()
print("Simulação Laplace concluída: fig_5_10.png a fig_5_12.png geradas.")
