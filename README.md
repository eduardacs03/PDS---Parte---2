# PDS---Parte---2

# Estudo Dirigido – Parte 2: Fourier, Laplace, Transformada-Z e Análise de Sistemas

- **Disciplina:** Processamento Digital de Sinais (PDS)
- **Integrantes:** Maria Eduarda Correia Sousa
- **Período / Ano:** 2026

## Descrição do Problema
Este repositório contém as simulações computacionais, os scripts de análise, os conjuntos de dados e o relatório técnico referentes à **Parte 2 do Estudo Dirigido de Processamento Digital de Sinais (IFPB – 2026.2)**. O objetivo é aprofundar a análise de sinais e sistemas no domínio da frequência e dos planos complexos, abrangendo exponenciais complexas, Transformada de Fourier em Tempo Discreto (DTFT), Transformada Discreta de Fourier (DFT), Transformada Rápida de Fourier (FFT), resolução espectral, frequência normalizada, critério de Nyquist, *aliasing*, janelamento e vazamento espectral, Transformada de Laplace (plano-$s$) e Transformada-$Z$ (plano-$z$).

No **Mini Projeto Integrador**, dá-se continuidade à simulação de aquisição e processamento de sinais de vibração iniciada na Parte 1, analisando o sinal composto por duas componentes senoidais ($5\text{ Hz}$ com amplitude $1,0$ e $15\text{ Hz}$ com amplitude $0,3$) amostrado a $f_s = 100\text{ Hz}$ ($T_s = 0,01\text{ s}$, $N = 200$ amostras, $\Delta f = 0,5\text{ Hz}$). Para solucionar o problema de caracterização espectral e modelagem dinâmica, aplicaram-se algoritmos de DFT/FFT, testes de subamostragem ($f_{s,\text{sub}} = 20\text{ Hz}$), janelas espectrais (Retangular, Hann e Hamming) e a discretização de um sistema contínuo de primeira ordem:
- **Sistemas Analisados (Contínuo e Discreto):** Sistema contínuo $H(s) = \frac{1}{0,05s + 1}$ ($\tau = 0,05\text{ s}$, polo estável em $s = -20\text{ s}^{-1}$) discretizado via retenção de ordem zero (ZOH) para $H(z) = \frac{0,1813}{1 - 0,8187z^{-1}}$ (polo estável em $z = 0,8187$, interior ao círculo unitário).

---

## Ferramenta Computacional Utilizada
- **Linguagem:** Python 3.10+
- **Bibliotecas:**
  - `numpy` (geração de sinais compostos, cálculo matricial da DFT, algoritmo FFT `np.fft`, funções de janela e exportação de dados `.csv`)
  - `matplotlib` (visualização espectral, resposta temporal e diagramas de polos/ROC nos planos-$s$ e $z$)
  - `scipy` (`scipy.signal.lfilter` para simulação da resposta ao degrau do sistema discreto recursivo)

---

## Organização dos Arquivos

```text
PDS-Parte-2/
├── relatorio/
│   └── PDS___Estudo_Dirigido_Parte_2___2026_2.pdf
├── simulacoes/
│   ├── fourier/
│   │   └── sim_fourier.py
│   ├── dft-fft/
│   │   └── sim_dft_fft.py
│   ├── nyquist-aliasing/
│   │   └── sim_nyquist_aliasing.py
│   ├── janelamento/
│   │   └── sim_janelamento.py
│   ├── laplace/
│   │   └── sim_laplace.py
│   └── transformada-z/
│       └── sim_transformada_z.py
├── mini-projeto/
│   ├── codigo/
│   │   └── sim_mini_projeto.py
│   ├── dados/
│   │   └── sinal_vibracao_fs100Hz.csv
│   └── figuras/
│       ├── fig_6_19_sinal_amostrado.png
│       ├── fig_6_20_espectro_fft.png
│       ├── fig_6_21_nyquist.png
│       ├── fig_6_22_aliasing.png
│       ├── fig_6_23_janelas.png
│       ├── fig_6_24_sistema_continuo.png
│       └── fig_6_25_plano_z.png
├── resultados/
│   ├── fig_5_01.png
│   ├── fig_5_02.png
│   ├── fig_5_03.png
│   ├── fig_5_04.png
│   ├── fig_5_05.png
│   ├── fig_5_06.png
│   ├── fig_5_07.png
│   ├── fig_5_08.png
│   ├── fig_5_09.png
│   ├── fig_5_10.png
│   ├── fig_5_11.png
│   ├── fig_5_12.png
│   ├── fig_5_13.png
│   ├── fig_5_14.png
│   ├── fig_5_15.png
│   ├── fig_5_16.png
│   ├── fig_5_17.png
│   └── fig_5_18.png
└── README.md
