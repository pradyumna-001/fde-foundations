"""40 mensagens de WhatsApp de uma loja de motos (dados sintéticos).

score: saída de um classificador hipotético (0-1) para "lead quente".
lead_quente: rótulo real (1 = era lead de verdade, comprou ou agendou).
"""

MENSAGENS = [
    # (score, lead_quente)
    (0.97, 1), (0.95, 1), (0.93, 1), (0.91, 1), (0.89, 1),
    (0.88, 0), (0.86, 1), (0.84, 1), (0.82, 0), (0.80, 1),
    (0.78, 1), (0.76, 0), (0.74, 1), (0.72, 1), (0.70, 0),
    (0.68, 1), (0.66, 0), (0.64, 1), (0.62, 0), (0.60, 1),
    (0.58, 0), (0.56, 1), (0.54, 0), (0.52, 0), (0.50, 1),
    (0.48, 0), (0.46, 0), (0.44, 1), (0.42, 0), (0.40, 0),
    (0.38, 1), (0.36, 0), (0.34, 0), (0.32, 0), (0.30, 1),
    (0.27, 0), (0.24, 0), (0.21, 0), (0.18, 0), (0.15, 0),
]

SCORES = [s for s, _ in MENSAGENS]
ROTULOS = [r for _, r in MENSAGENS]
