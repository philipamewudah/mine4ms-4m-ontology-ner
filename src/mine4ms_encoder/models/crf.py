"""Linear-chain CRF over BIO tags (O=0, B=1, I=2) with hard BIO constraints.

Masks must be prefix masks (True for the first n positions). Rows with length 0 are allowed
and give a zero loss.
"""
from __future__ import annotations

import torch
from torch import nn

NEG = -1e4


class CRF(nn.Module):
    def __init__(self, num_tags: int = 3):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))   # [from, to]
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))
        trans_c = torch.zeros(num_tags, num_tags)
        start_c = torch.zeros(num_tags)
        if num_tags == 3:
            trans_c[0, 2] = NEG     # O -> I invalid
            start_c[2] = NEG        # sequence cannot start with I
        self.register_buffer("trans_c", trans_c)
        self.register_buffer("start_c", start_c)

    def _trans(self):
        return self.transitions + self.trans_c, self.start + self.start_c

    @staticmethod
    def _fix(mask: torch.Tensor):
        lengths = mask.long().sum(1)
        empty = lengths == 0
        m = mask.clone()
        m[:, 0] = True               # dummy step for empty rows; their result is zeroed later
        return m, empty

    def _log_partition(self, em, mask, trans, start):
        alpha = start + em[:, 0]
        for t in range(1, em.size(1)):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0), dim=1) + em[:, t]
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end, dim=1)

    def _score(self, em, tags, mask, trans, start):
        b = torch.arange(em.size(0), device=em.device)
        score = start[tags[:, 0]] + em[b, 0, tags[:, 0]]
        for t in range(1, em.size(1)):
            s = trans[tags[:, t - 1], tags[:, t]] + em[b, t, tags[:, t]]
            score = score + s * mask[:, t]
        last = mask.long().sum(1) - 1
        score = score + self.end[tags[b, last]]
        return score

    def nll(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Per-sequence negative log-likelihood, shape [B]."""
        if emissions.size(1) == 0:
            return emissions.new_zeros(emissions.size(0))
        mask, empty = self._fix(mask.bool())
        trans, start = self._trans()
        tags = tags.clamp(min=0)
        nll = self._log_partition(emissions, mask, trans, start) - self._score(emissions, tags, mask, trans, start)
        return nll.masked_fill(empty, 0.0)

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        bsz = emissions.size(0)
        if emissions.size(1) == 0:
            return [[] for _ in range(bsz)]
        lengths = mask.long().sum(1).tolist()
        mask, _ = self._fix(mask.bool())
        trans, start = self._trans()
        score = start + emissions[:, 0]
        history = []
        for t in range(1, emissions.size(1)):
            cand = score.unsqueeze(2) + trans.unsqueeze(0)
            best, idx = cand.max(dim=1)
            nxt = best + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)
            history.append(idx)
        score = score + self.end
        paths = []
        for i in range(bsz):
            n = lengths[i]
            if n == 0:
                paths.append([])
                continue
            last = int(score[i].argmax())
            path = [last]
            for t in range(n - 1, 0, -1):
                last = int(history[t - 1][i, last])
                path.append(last)
            paths.append(path[::-1])
        return paths

    @torch.no_grad()
    def marginals(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Posterior tag marginals p(y_t = k | x), shape [B, L, T] (zeros past each length)."""
        bsz, L, T = emissions.shape
        if L == 0:
            return emissions.new_zeros(bsz, 0, T)
        maskb, empty = self._fix(mask.bool())
        trans, start = self._trans()
        alphas = [start + emissions[:, 0]]
        for t in range(1, L):
            nxt = torch.logsumexp(alphas[-1].unsqueeze(2) + trans.unsqueeze(0), 1) + emissions[:, t]
            alphas.append(torch.where(maskb[:, t].unsqueeze(1), nxt, alphas[-1]))
        lengths = maskb.long().sum(1)
        betas = [None] * L
        beta = self.end.expand(bsz, T).clone()
        for t in range(L - 1, -1, -1):
            is_last = (lengths - 1) == t
            beyond = t >= lengths
            if t < L - 1:
                prop = torch.logsumexp(trans.unsqueeze(0) + (emissions[:, t + 1] + betas[t + 1]).unsqueeze(1), 2)
                beta = torch.where(is_last.unsqueeze(1), self.end.expand(bsz, T), prop)
            else:
                beta = self.end.expand(bsz, T).clone()
            beta = torch.where(beyond.unsqueeze(1), torch.zeros_like(beta), beta)
            betas[t] = beta
        log_z = torch.logsumexp(alphas[-1] + self.end, 1)
        post = torch.stack([alphas[t] + betas[t] for t in range(L)], 1) - log_z.view(-1, 1, 1)
        probs = post.exp() * mask.bool().unsqueeze(2)
        probs[empty] = 0.0
        return probs
