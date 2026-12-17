"""Irregular-time cascade propagation and joint Gaussian conditioning."""
import torch

@torch.jit.script
def scan(y: torch.Tensor, observation: torch.Tensor, noise: torch.Tensor,
         drift: torch.Tensor, process: torch.Tensor, jump: torch.Tensor,
         injection: torch.Tensor, jump_var: torch.Tensor, dt: torch.Tensor,
         transition: torch.Tensor, initial: torch.Tensor, known: torch.Tensor,
         active: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor,
         recovery: torch.Tensor):
    predictions = torch.jit.annotate(list[torch.Tensor], [])
    variances = torch.jit.annotate(list[torch.Tensor], [])
    gains = torch.jit.annotate(list[torch.Tensor], [])
    eye = torch.eye(mean.size(-1), dtype=mean.dtype, device=mean.device)[None]
    for i in range(y.size(1)):
        advanced = torch.matmul(transition[:, i], recovery[..., None]).squeeze(-1)
        change = drift[:, i]*dt[:, i] + (recovery-advanced).sum(-1) + jump[:, i]
        prior = mean + torch.cat([change[:, None], torch.zeros_like(mean[:, 1:])], -1)
        q = process[:, i]*dt[:, i] + jump_var[:, i]
        q_vector = torch.cat([q[:, None], torch.zeros_like(mean[:, 1:])], -1)
        p = covariance + torch.diag_embed(q_vector)
        h = observation[:, i]
        ph = torch.matmul(p, h.transpose(-1, -2))
        chol = torch.linalg.cholesky(torch.matmul(h, ph)+noise[:, i])
        k = torch.cholesky_solve(ph.transpose(-1, -2), chol).transpose(-1, -2)
        innovation = y[:, i]-torch.matmul(h, prior[..., None]).squeeze(-1)
        updated = prior+torch.matmul(k, innovation[..., None]).squeeze(-1)
        a = eye-torch.matmul(k, h)
        updated_p = a@p@a.transpose(-1, -2)+k@noise[:, i]@k.transpose(-1, -2)
        updated_p = .5*(updated_p+updated_p.transpose(-1, -2))
        use = active[:, i] & (known[:, i] < .5)
        mean = torch.where(use[:, None], updated, mean)
        covariance = torch.where(use[:, None, None], updated_p, covariance)
        recovery = torch.where(active[:, i, None], advanced+injection[:, i], recovery)
        predictions.append(initial[:, i]+mean[:, 0])
        variances.append(covariance[:, 0, 0])
        reduction = (p[:, 0, 0]-updated_p[:, 0, 0])/p[:, 0, 0].clamp_min(1e-12)
        gains.append(torch.where(use, reduction, torch.zeros_like(reduction)))
    return (torch.stack(predictions, 1), torch.stack(variances, 1), torch.stack(gains, 1),
            mean, covariance, recovery)
