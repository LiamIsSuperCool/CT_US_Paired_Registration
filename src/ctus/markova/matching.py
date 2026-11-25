"""
Dual softmax with a sink (Markova Eqs. 1-2) and the frozen match rule (build steps 4c-4e).

Scores: S[i, j] = <US descriptor i, CT descriptor j>. The sink alpha is an extra column (for every
US row) and an extra row (for every CT column). Always computed in float32.

    row log-probability    log softmax over CT cells + sink, for each US row
    column log-probability log softmax over US cells + sink, for each CT column
    dual score             row log-probability + column log-probability  (log of A[i, j], Eq. 2)

Match rule (fixed before training, .ai_duo/20261125_121316): for every valid US row take the real CT
cell with the highest dual score; reject the row if that cell's row log-probability is below the
row's sink log-probability. One match per US row, no mutual-nearest-neighbour requirement.
"""

import torch


def log_probabilities(us, ct, alpha):
    """
    us (U, D), ct (C, D) float32, alpha scalar tensor.
    Returns row_log (U, C), sink_row_log (U,), column_log (U, C).
    """
    us, ct = us.float(), ct.float()
    logits = us @ ct.T
    alpha = alpha.float()
    row_norm = torch.logsumexp(torch.cat([logits, alpha.expand(len(us), 1)], dim=1), dim=1)
    column_norm = torch.logsumexp(torch.cat([logits, alpha.expand(1, len(ct))], dim=0), dim=0)
    row_log = logits - row_norm[:, None]
    column_log = logits - column_norm[None, :]
    return row_log, alpha - row_norm, column_log


def match(us, ct, alpha):
    """
    The frozen match rule. Returns best CT cell per US row (U,), whether the row is accepted (U,),
    and the dual score of the best cell (U,).
    """
    row_log, sink_row_log, column_log = log_probabilities(us, ct, alpha)
    dual = row_log + column_log
    score, best = dual.max(dim=1)
    accepted = row_log.gather(1, best[:, None])[:, 0] >= sink_row_log
    return best, accepted, score
