import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Detecta se está no Google Colab ou rodando localmente na pasta mini-projeto/codigo/
IN_COLAB = False
try:
    import google.colab
    from google.colab import files
    IN_COLAB = True
except ImportError:
    pass

PASTA_FIGURAS = "mini_projeto_figuras" if IN_COLAB else "../figuras"
PASTA_DADOS = "mini_projeto_dados" if IN_COLAB else "../dados"
os.makedirs(PASTA_FIGURAS, exist_ok=True)
os.makedirs(PASTA_DADOS, exist_ok=True)

# Estilo visual padronizado
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

C_NAVY = "#1B365D"
C_TEAL = "#006D77"
C_ORANGE = "#D35400"
C_RED = "#C0392B"
C_GREEN = "#1E8449"
C_GRAY = "#64748B"

def style_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

# ==============================================================================
# PARÂMETROS OFICIAIS DO MINI PROJETO (SEÇÃO 6.3)
# ==============================================================================
fs = 100.0          # Frequência de amostragem (Hz)
Ts = 1.0 / fs       # Período de amostragem = 0,01 s
duracao = 2.0       # Duração do registro (s)
N = int(fs * duracao)  # 200 amostras -> df = 0,5 Hz

f1, A1 = 5.0, 1.0   # Componente 1: 5 Hz, amplitude 1
f2, A2 = 15.0, 0.3  # Componente 2: 15 Hz, amplitude 0,3

# Sinal contínuo (alta resolução para visualização) e sequência discreta x[n]
t_cont = np.linspace(0, duracao, 4000)
x_cont = A1 * np.cos(2 * np.pi * f1 * t_cont) + A2 * np.cos(2 * np.pi * f2 * t_cont)

n = np.arange(N)
t_disc = n * Ts
x_disc = A1 * np.cos(2 * np.pi * f1 * t_disc) + A2 * np.cos(2 * np.pi * f2 * t_disc)

# Salva o dataset gerado na pasta dados/
np.savetxt(
    f"{PASTA_DADOS}/sinal_vibracao_fs100Hz.csv",
    np.column_stack((n, t_disc, x_disc)),
    delimiter=",",
    header="amostra_n,tempo_s,amplitude_x",
    comments=""
)

# ==============================================================================
# FIGURA 19 (6.5): Sinal de vibração original e sua representação discreta
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 4.4), dpi=300)

# Registro completo (2,0 s = 200 amostras)
ax1.plot(t_cont, x_cont, color=C_NAVY, lw=1.3, label=r"Sinal Contínuo $x(t) = \cos(2\pi \cdot 5t) + 0,3\cos(2\pi \cdot 15t)$")
ax1.set_title("Registro Completo do Sinal de Vibração (Duração = 2,0 s; N = 200 amostras)", fontsize=9.5, fontweight="bold")
ax1.set_ylabel("Amplitude", fontsize=8.5)
ax1.set_xlim(0, 2.0)
ax1.legend(fontsize=7.8, loc="upper right")
style_ax(ax1)

# Zoom nos primeiros 0,4 s para visualizar as amostras x[n] = x(nTs)
mask_c = t_cont <= 0.4
mask_d = t_disc <= 0.4
ax2.plot(t_cont[mask_c], x_cont[mask_c], "--", color=C_GRAY, lw=1.2, label="Forma de onda contínua x(t)")
ax2.stem(t_disc[mask_d], x_disc[mask_d], linefmt=C_TEAL, markerfmt="o", basefmt="k-", label="Sequência amostrada x[n] = x(nTs) (Ts = 0,01 s)")
ax2.set_title("Detalhe da Amostragem Discreta (Primeiros 0,4 s)", fontsize=9.5, fontweight="bold")
ax2.set_xlabel("Tempo (s)", fontsize=8.5)
ax2.set_ylabel("Amplitude", fontsize=8.5)
ax2.set_xlim(0, 0.4)
ax2.legend(fontsize=7.8, loc="upper right")
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_19_sinal_amostrado.png")
plt.close()

# ==============================================================================
# FIGURA 20 (6.6): Espectro de amplitude do sinal obtido pela FFT (e DFT)
# ==============================================================================
def dft_direta(seq):
    N_len = len(seq)
    k = np.arange(N_len).reshape((N_len, 1))
    n_v = np.arange(N_len)
    return np.dot(np.exp(-2j * np.pi * k * n_v / N_len), seq)

X_dft = dft_direta(x_disc)
X_fft = np.fft.fft(x_disc)
freqs = np.fft.fftfreq(N, Ts)[:N // 2]
mag_dft = (2.0 / N) * np.abs(X_dft[:N // 2])
mag_fft = (2.0 / N) * np.abs(X_fft[:N // 2])

fig, ax = plt.subplots(figsize=(8.2, 3.0), dpi=300)
ax.stem(freqs, mag_fft, linefmt=C_NAVY, markerfmt="o", basefmt="k-", label="FFT (N = 200, Δf = 0,5 Hz)")
ax.plot(freqs, mag_dft, "x", color=C_ORANGE, markersize=6, label="DFT Direta (validação)")
ax.annotate("Pico 1: 5,0 Hz\n(Amplitude = 1,0)", xy=(5.0, 1.0), xytext=(8.5, 0.88),
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.2, fontweight="bold", color=C_TEAL)
ax.annotate("Pico 2: 15,0 Hz\n(Amplitude = 0,3)", xy=(15.0, 0.3), xytext=(19.0, 0.45),
            arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4), fontsize=8.2, fontweight="bold", color=C_ORANGE)
ax.set_xlim(0, 50)
ax.set_ylim(0, 1.18)
ax.set_title("Espectro de Amplitude Obtido pela FFT e DFT (fs = 100 Hz, Δf = 0,5 Hz)", fontsize=9.5, fontweight="bold")
ax.set_xlabel("Frequência (Hz)", fontsize=8.5)
ax.set_ylabel("Amplitude |X[k]|", fontsize=8.5)
ax.legend(fontsize=8, loc="upper right")
style_ax(ax)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_20_espectro_fft.png")
plt.close()

# ==============================================================================
# FIGURA 21 (6.7): Frequências presentes no sinal e frequência de Nyquist
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.2, 2.8), dpi=300)
ax.axvspan(0, 15, color=C_GREEN, alpha=0.14, label="Faixa Espectral do Sinal (0 a 15 Hz)")
ax.axvline(5, color=C_TEAL, lw=2.0, label="Componente f1 = 5 Hz")
ax.axvline(15, color=C_ORANGE, lw=2.2, label="Maior frequência fmáx = 15 Hz")
ax.axvline(30, color="#7D3C98", ls="--", lw=1.8, label="Taxa mínima de Nyquist (2·fmáx = 30 Hz)")
ax.axvline(50, color=C_NAVY, lw=2.4, label="Frequência de Nyquist (fN = fs/2 = 50 Hz)")
ax.axvline(100, color=C_RED, ls="-.", lw=2.0, label="Frequência de Amostragem (fs = 100 Hz)")

ax.set_xlim(0, 108)
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xlabel("Frequência (Hz)", fontsize=8.5)
ax.set_title("Relação entre as Componentes do Sinal, Limite de Nyquist (50 Hz) e fs (100 Hz)", fontsize=9.3, fontweight="bold")
ax.legend(fontsize=7.3, loc="center right")
style_ax(ax, grid=False)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_21_nyquist.png")
plt.close()

# ==============================================================================
# FIGURA 22 (6.8): Comparação entre o espectro sem aliasing e com aliasing
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.0), dpi=300)

# Esquerda: Sem aliasing (fs = 100 Hz)
ax1.stem(freqs, mag_fft, linefmt=C_GREEN, markerfmt="o", basefmt="k-")
ax1.set_xlim(0, 25)
ax1.set_ylim(0, 1.18)
ax1.set_title("Sem Aliasing (fs = 100 Hz > 30 Hz)", fontsize=9.2, fontweight="bold")
ax1.set_xlabel("Frequência (Hz)", fontsize=8.2)
ax1.set_ylabel("Amplitude", fontsize=8.2)
ax1.annotate("5 Hz (A=1,0)", xy=(5, 1.0), xytext=(7.5, 0.95), fontsize=7.8, fontweight="bold", color=C_GREEN)
ax1.annotate("15 Hz (A=0,3)", xy=(15, 0.3), xytext=(15.5, 0.45), fontsize=7.8, fontweight="bold", color=C_GREEN)
style_ax(ax1)

# Direita: Com aliasing (fs = 20 Hz -> fN = 10 Hz -> 15 Hz dobra para |15 - 20| = 5 Hz!)
fs_alias = 20.0
N_alias = int(fs_alias * duracao)  # 40 amostras
t_alias = np.arange(N_alias) / fs_alias
x_alias = A1 * np.cos(2 * np.pi * f1 * t_alias) + A2 * np.cos(2 * np.pi * f2 * t_alias)
f_alias = np.fft.rfftfreq(N_alias, 1.0 / fs_alias)
mag_alias = (2.0 / N_alias) * np.abs(np.fft.rfft(x_alias))

ax2.stem(f_alias, mag_alias, linefmt=C_RED, markerfmt="o", basefmt="k-")
ax2.set_xlim(0, 11)
ax2.set_ylim(0, 1.48)
ax2.annotate("Sobreposição em 5 Hz!\n(1,0 + 0,3 = 1,30)\nf_aparente = |15 - 20| = 5 Hz",
             xy=(5.0, 1.30), xytext=(5.4, 1.02),
             arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4), fontsize=7.5, fontweight="bold", color=C_RED)
ax2.set_title("Com Aliasing (fs = 20 Hz; fN = 10 Hz)", fontsize=9.2, fontweight="bold")
ax2.set_xlabel("Frequência (Hz)", fontsize=8.2)
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_22_aliasing.png")
plt.close()

# ==============================================================================
# FIGURA 23 (6.9): Comparação dos espectros com diferentes janelas
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.0), dpi=300)

w_rect = np.ones(N)
w_hann = np.hanning(N)
w_hamm = np.hamming(N)

# Zero-padding para visualizar o formato contínuo dos lóbulos principais e laterais
N_zp = 4096
f_zp = np.fft.rfftfreq(N_zp, Ts)

for w_arr, col, lbl in [(w_rect, C_NAVY, "Retangular"), (w_hann, C_ORANGE, "Hann"), (w_hamm, C_GREEN, "Hamming")]:
    X_w = np.abs(np.fft.rfft(x_disc * w_arr, n=N_zp)) / (np.sum(w_arr) / 2.0)
    spec_db = 20.0 * np.log10(np.maximum(X_w, 1e-5))
    ax1.plot(f_zp, X_w, color=col, lw=1.4, label=lbl)
    ax2.plot(f_zp, spec_db, color=col, lw=1.4, label=lbl)

ax1.set_xlim(0, 25)
ax1.set_ylim(0, 1.12)
ax1.set_title("Espectro Linear (Largura do Lóbulo Principal)", fontsize=9.0, fontweight="bold")
ax1.set_xlabel("Frequência (Hz)", fontsize=8.2)
ax1.set_ylabel("Amplitude Normalizada", fontsize=8.2)
ax1.legend(fontsize=7.5)
style_ax(ax1)

ax2.set_xlim(0, 25)
ax2.set_ylim(-85, 5)
ax2.set_title("Espectro em dB (Atenuação dos Lóbulos Laterais)", fontsize=9.0, fontweight="bold")
ax2.set_xlabel("Frequência (Hz)", fontsize=8.2)
ax2.set_ylabel("Magnitude (dB)", fontsize=8.2)
ax2.legend(fontsize=7.5, loc="upper right")
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_23_janelas.png")
plt.close()

# ==============================================================================
# FIGURA 24 (6.10): Resposta ao degrau e localização do polo no plano-s
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.0), dpi=300)

tau = 0.05
sp = -1.0 / tau  # s = -20
tc_sys = np.linspace(0, 0.35, 400)
y_step_c = 1.0 - np.exp(sp * tc_sys)

ax1.plot(tc_sys, np.ones_like(tc_sys), "--", color=C_GRAY, lw=1.2, label="Entrada Degrau u(t)")
ax1.plot(tc_sys, y_step_c, color=C_TEAL, lw=2.2, label=r"Saída $y(t) = 1 - e^{-20t}$")
ax1.plot(tau, 1.0 - np.exp(-1), "o", color=C_ORANGE, markersize=6.5)
ax1.annotate("τ = 0,05 s\n(63,2%)", xy=(tau, 0.632), xytext=(0.11, 0.50),
             arrowprops=dict(arrowstyle="->", color=C_ORANGE), fontsize=7.8, fontweight="bold", color=C_ORANGE)
ax1.set_title(r"Resposta ao Degrau de $H(s) = \frac{1}{0,05s + 1}$", fontsize=9.2, fontweight="bold")
ax1.set_xlabel("Tempo (s)", fontsize=8.2)
ax1.set_ylabel("Amplitude", fontsize=8.2)
ax1.legend(fontsize=7.5, loc="lower right")
style_ax(ax1)

ax2.axvspan(-28, 0, color=C_GREEN, alpha=0.12, label=r"Semiplano Esquerdo ($\operatorname{Re}(s) < 0$)")
ax2.axvline(0, color="k", lw=1.2)
ax2.axhline(0, color="k", lw=1.0)
ax2.scatter([sp], [0], marker="x", s=120, color=C_NAVY, lw=2.5, zorder=5, label=r"Polo $s = -20$ (Estável)")
ax2.set_xlim(-28, 5)
ax2.set_ylim(-5, 5)
ax2.set_title("Localização do Polo no Plano-s", fontsize=9.2, fontweight="bold")
ax2.set_xlabel(r"Parte Real $\sigma$", fontsize=8.2)
ax2.set_ylabel(r"Parte Imaginária $j\omega$", fontsize=8.2)
ax2.legend(fontsize=7.5, loc="upper left")
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_24_sistema_continuo.png")
plt.close()

# ==============================================================================
# FIGURA 25 (6.11): Localização do polo no plano-z (e comparação degrau ZOH)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.1), dpi=300)

a_z = np.exp(-Ts / tau)  # e^(-0,01/0,05) = e^(-0,2) ≈ 0,8187
th = np.linspace(0, 2 * np.pi, 400)

# Esquerda: Plano-z e círculo unitário
ax1.add_patch(plt.Circle((0, 0), 1.0, color=C_GREEN, alpha=0.12, zorder=1))
ax1.plot(np.cos(th), np.sin(th), "--", color="k", lw=1.3, label="Círculo Unitário |z| = 1")
ax1.scatter([a_z], [0], marker="x", s=120, color=C_NAVY, lw=2.5, zorder=5, label=f"Polo z = {a_z:.4f} (|z| < 1)")
ax1.axhline(0, color="k", lw=0.8)
ax1.axvline(0, color="k", lw=0.8)
ax1.set_aspect("equal")
ax1.set_xlim(-1.35, 1.35)
ax1.set_ylim(-1.35, 1.35)
ax1.set_title(r"Localização do Polo no Plano-z ($H(z)=\frac{0,1813}{1-0,8187z^{-1}}$)", fontsize=8.8, fontweight="bold")
ax1.set_xlabel("Parte Real", fontsize=8.2)
ax1.set_ylabel("Parte Imaginária", fontsize=8.2)
ax1.legend(fontsize=7.2, loc="upper left")
style_ax(ax1)

# Direita: Resposta ao degrau contínua vs discreta (ZOH)
n_st = np.arange(0, 36)
t_st = n_st * Ts
y_step_d = signal.lfilter([1.0 - a_z], [1.0, -a_z], np.ones_like(n_st, dtype=float))
ax2.plot(tc_sys, y_step_c, "-", color=C_GRAY, lw=1.5, label="Contínuo y(t)")
ax2.stem(t_st, y_step_d, linefmt=C_TEAL, markerfmt="o", basefmt="k-", label="Discreto ZOH y[n]")
ax2.set_title("Equivalência na Resposta ao Degrau (ZOH)", fontsize=9.0, fontweight="bold")
ax2.set_xlabel("Tempo (s)", fontsize=8.2)
ax2.set_ylabel("Amplitude", fontsize=8.2)
ax2.legend(fontsize=7.5, loc="lower right")
style_ax(ax2)

plt.tight_layout()
plt.savefig(f"{PASTA_FIGURAS}/fig_6_25_plano_z.png")
plt.close()

# ==============================================================================
# COMPACTAÇÃO AUTOMÁTICA SE ESTIVER NO GOOGLE COLAB
# ==============================================================================
if IN_COLAB:
    zip_name = "Mini_Projeto_Secao6_Figuras_e_Dados.zip"
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for pasta in [PASTA_FIGURAS, PASTA_DADOS]:
            for arq in sorted(os.listdir(pasta)):
                zf.write(os.path.join(pasta, arq))
    print(f"Concluído no Colab! Arquivo '{zip_name}' pronto para download.")
    files.download(zip_name)
else:
    print("Concluído! Figuras salvas em '../figuras/' e CSV em '../dados/'.")
