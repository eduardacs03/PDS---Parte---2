import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

PASTA_SAIDA = "../../resultados"
os.makedirs(PASTA_SAIDA, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY, C_TEAL, C_ORANGE, C_RED, C_GREEN, C_GRAY = "#1B365D", "#006D77", "#D35400", "#C0392B", "#1E8449", "#64748B"

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

fs = 100.0
Ts = 1.0 / fs          # 0,01 s
sp = -20.0
a_z = np.exp(sp * Ts)  # e^(-0,2) ≈ 0,8187
th = np.linspace(0, 2 * np.pi, 400)

# --- Figura 13 (5.13): Transformada-Z ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 2.9), dpi=300)
n_z = np.arange(0, 25)
x_z = a_z ** n_z
ax1.stem(n_z, x_z, linefmt=C_NAVY, markerfmt="o", basefmt="k-")
ax1.set_title(r"Sequência $x[n] = (0,8187)^n u[n]$", fontsize=9.2, fontweight="bold")
ax1.set_xlabel("Amostra n", fontsize=8)
ax1.set_ylabel("Amplitude", fontsize=8)
style_ax(ax1)

w_z = np.linspace(-np.pi, np.pi, 400)
ax2.plot(w_z, np.abs(1.0 / (1.0 - a_z * np.exp(-1j * w_z))), color=C_TEAL, lw=2)
ax2.set_xticks([-np.pi, 0, np.pi])
ax2.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
ax2.set_title(r"Magnitude $|X(z)|$ para $|z| = 1$", fontsize=9.2, fontweight="bold")
ax2.set_xlabel(r"Frequência Angular $\omega$", fontsize=8)
ax2.set_ylabel(r"$|X(e^{j\omega})|$", fontsize=8)
style_ax(ax2)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_13.png")
plt.close()

# --- Figura 14 (5.14): ROC no Plano-z ---
fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=300)
ax.set_facecolor("#E0F2F1")
ax.add_patch(plt.Circle((0, 0), a_z, color="white", zorder=2))
ax.plot(np.cos(th), np.sin(th), "--", color=C_GREEN, lw=1.6, zorder=4, label="Círculo Unitário |z| = 1")
ax.plot(a_z * np.cos(th), a_z * np.sin(th), ":", color=C_RED, lw=1.4, zorder=4, label=f"Fronteira |z| = {a_z:.4f}")
ax.scatter([a_z], [0], marker="x", s=110, color=C_RED, lw=2.5, zorder=5, label=f"Polo z = {a_z:.4f}")
ax.axhline(0, color="k", lw=0.8, zorder=3)
ax.axvline(0, color="k", lw=0.8, zorder=3)
ax.text(-1.45, 1.08, f"ROC Causal:\n|z| > {a_z:.4f}", fontsize=8, fontweight="bold", color=C_TEAL)
ax.set_aspect("equal")
ax.set_xlim(-1.55, 1.55)
ax.set_ylim(-1.35, 1.35)
ax.set_title("Região de Convergência (ROC) no Plano-z", fontsize=9.2, fontweight="bold")
ax.set_xlabel("Parte Real", fontsize=8)
ax.set_ylabel("Parte Imaginária", fontsize=8)
ax.legend(fontsize=7.3, loc="lower left")
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_14.png")
plt.close()

# --- Figura 15 (5.15): Função de transferência discreta ---
fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
n_step = np.arange(0, 35)
u_n = np.ones_like(n_step, dtype=float)
y_step_d = signal.lfilter([1.0 - a_z], [1.0, -a_z], u_n)
ax.step(n_step, u_n, where="post", linestyle="--", color=C_GRAY, lw=1.3, label="Entrada Degrau u[n]")
ax.stem(n_step, y_step_d, linefmt=C_NAVY, markerfmt="o", basefmt="k-", label="Saída Discreta y[n]")
ax.set_title(r"Resposta ao Degrau do Sistema Discreto: $y[n] = 0,8187y[n-1] + 0,1813x[n]$", fontsize=9.2, fontweight="bold")
ax.set_xlabel("Amostra n", fontsize=8.5)
ax.set_ylabel("Amplitude y[n]", fontsize=8.5)
ax.legend(fontsize=8, loc="lower right")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_15.png")
plt.close()

# --- Figura 16 (5.16): Estabilidade no plano-z ---
fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=300)
ax.add_patch(plt.Circle((0, 0), 1.0, color=C_GREEN, alpha=0.11, zorder=1))
ax.plot(np.cos(th), np.sin(th), "--", color="k", lw=1.4, label="Círculo Unitário |z| = 1")
ax.scatter([a_z], [0], marker="x", s=110, color=C_NAVY, lw=2.5, zorder=5, label=f"Polo Estável z = {a_z:.4f} (|z| < 1)")
ax.scatter([1.0], [0], marker="x", s=95, color=C_ORANGE, lw=2.2, zorder=5, label="Marginalmente Estável |z| = 1")
ax.scatter([1.25], [0], marker="x", s=95, color=C_RED, lw=2.2, zorder=5, label="Polo Instável z = 1,25 (|z| > 1)")
ax.axhline(0, color="k", lw=0.8)
ax.axvline(0, color="k", lw=0.8)
ax.set_aspect("equal")
ax.set_xlim(-1.45, 1.55)
ax.set_ylim(-1.3, 1.3)
ax.set_title("Localização dos Polos em Relação ao Círculo Unitário", fontsize=9.2, fontweight="bold")
ax.set_xlabel("Parte Real", fontsize=8)
ax.set_ylabel("Parte Imaginária", fontsize=8)
ax.legend(fontsize=7.0, loc="upper left")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_16.png")
plt.close()

# --- Figura 17 (5.17): Relação entre Transformada-Z e DTFT ---
fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=300)
ax.plot(np.cos(th), np.sin(th), color=C_TEAL, lw=2.2, label=r"Contorno DTFT: $z = e^{j\omega}$ ($|z|=1$)")
ang_17 = 0.3 * np.pi
ax.plot([0, np.cos(ang_17)], [0, np.sin(ang_17)], "--", color=C_ORANGE, lw=1.6)
ax.scatter([np.cos(ang_17)], [np.sin(ang_17)], color=C_ORANGE, s=60, zorder=5)
ax.text(0.58, 0.85, r"$z = e^{j0,3\pi}$ (15 Hz)", fontsize=8.5, fontweight="bold", color=C_ORANGE)
ax.text(1.05, 0.04, r"$\omega = 0$", fontsize=8, color=C_NAVY)
ax.text(-1.42, 0.04, r"$\omega = \pm\pi$", fontsize=8, color=C_NAVY)
ax.axhline(0, color="k", lw=0.8)
ax.axvline(0, color="k", lw=0.8)
ax.set_aspect("equal")
ax.set_xlim(-1.55, 1.55)
ax.set_ylim(-1.35, 1.35)
ax.set_title(r"Avaliação da Transformada-Z sobre o Círculo Unitário ($X(e^{j\omega}) = X(z)|_{z=e^{j\omega}}$)", fontsize=8.8, fontweight="bold")
ax.set_xlabel("Parte Real", fontsize=8)
ax.set_ylabel("Parte Imaginária", fontsize=8)
ax.legend(fontsize=7.5, loc="lower left")
style_ax(ax)
plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_17.png")
plt.close()

# --- Figura 18 (5.18): Relação entre Laplace e Transformada-Z ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=300)
ax1.axvspan(-26, 0, color=C_GREEN, alpha=0.12, label="SPE (σ < 0)")
ax1.axvline(0, color="k", lw=1.2)
ax1.axhline(0, color="k", lw=1.0)
ax1.scatter([sp], [0], marker="x", s=120, color=C_NAVY, lw=2.5, zorder=5, label=r"$s_p = -20\text{ s}^{-1}$")
ax1.set_xlim(-26, 4)
ax1.set_ylim(-5, 5)
ax1.set_title("Plano-s Contínuo", fontsize=9.2, fontweight="bold")
ax1.set_xlabel(r"Parte Real $\sigma$", fontsize=8)
ax1.set_ylabel(r"Parte Imaginária $j\omega$", fontsize=8)
ax1.legend(fontsize=7.5, loc="upper left")
style_ax(ax1)

ax2.add_patch(plt.Circle((0, 0), 1.0, color=C_GREEN, alpha=0.12, zorder=1))
ax2.plot(np.cos(th), np.sin(th), "--", color="k", lw=1.3, label="Círculo Unitário")
ax2.scatter([a_z], [0], marker="x", s=120, color=C_NAVY, lw=2.5, zorder=5, label=r"$z_p = e^{-20(0,01)} \approx 0,8187$")
ax2.axhline(0, color="k", lw=0.8)
ax2.axvline(0, color="k", lw=0.8)
ax2.set_aspect("equal")
ax2.set_xlim(-1.35, 1.35)
ax2.set_ylim(-1.35, 1.35)
ax2.set_title(r"Plano-z Mapeado via $z = e^{sT_s}$", fontsize=9.2, fontweight="bold")
ax2.set_xlabel("Parte Real", fontsize=8)
ax2.set_ylabel("Parte Imaginária", fontsize=8)
ax2.legend(fontsize=7.3, loc="upper left")
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_SAIDA}/fig_5_18.png")
plt.close()
print("Simulação Transformada-Z concluída: fig_5_13.png a fig_5_18.png geradas.")
