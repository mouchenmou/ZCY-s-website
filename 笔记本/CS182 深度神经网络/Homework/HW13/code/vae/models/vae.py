import torch
import utils as ut
from models import nns
from torch import nn
from torch.nn import functional as F

class VAE(nn.Module):
    def __init__(self, nn='v1', name='vae', z_dim=2):
        super().__init__()
        self.name = name
        self.z_dim = z_dim
        # Small note: unfortunate name clash with torch.nn
        # nn here refers to the specific architecture file found in
        # codebase/models/nns/*.py
        # models = getattr(nns, nn)
        self.enc = nns.Encoder(self.z_dim)
        self.dec = nns.Decoder(self.z_dim)

        # Set prior as fixed parameter attached to Module
        self.z_prior_m = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.z_prior_v = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.z_prior = (self.z_prior_m, self.z_prior_v)

    def negative_elbo_bound(self, x):
        """
        Computes the Evidence Lower Bound, KL and, Reconstruction costs

        Args:
            x: tensor: (batch, dim): Observations

        Returns:
            nelbo: tensor: (): Negative evidence lower bound
            kl: tensor: (): ELBO KL divergence to prior
            rec: tensor: (): ELBO Reconstruction term
        """
        ################################################################################
        # TODO: Modify/complete the code here
        # Compute negative Evidence Lower Bound and its KL and Rec decomposition
        #
        # Note that nelbo = kl + rec
        #
        # Outputs should all be scalar (averages over the batch)
        #
        # You may find these useful: self.enc.encode, self.dec.decode,
        # ut.sample_gaussian, ut.kl_normal, ut.log_bernoulli_with_logits,
        # and the prior self.z_prior = (mean, variance)
        ################################################################################
        # Encoder: q(z|x) = N(m, diag(v))
        m, v = self.enc.encode(x)
        # One Monte-Carlo sample z ~ q(z|x) via the reparameterization trick
        z = ut.sample_gaussian(m, v)
        # Decoder: Bernoulli logits of p(x|z)
        logits = self.dec.decode(z)

        # Reconstruction term: -E_q[log p(x|z)] ~ -log p(x|z^(1)), per sample
        rec = -ut.log_bernoulli_with_logits(x, logits)
        # KL(q(z|x) || p(z)), closed form for two diagonal Gaussians, per sample
        kl = ut.kl_normal(m, v, self.z_prior[0], self.z_prior[1])

        # Average over the mini-batch
        rec = rec.mean()
        kl = kl.mean()
        nelbo = kl + rec
        ################################################################################
        # End of code modification
        ################################################################################
        return nelbo, kl, rec

    def loss(self, x):
        nelbo, kl, rec = self.negative_elbo_bound(x)
        loss = nelbo

        summaries = dict((
            ('train/loss', nelbo),
            ('gen/elbo', -nelbo),
            ('gen/kl_z', kl),
            ('gen/rec', rec),
        ))

        return loss, summaries

    def sample_sigmoid(self, batch):
        z = self.sample_z(batch)
        return self.compute_sigmoid_given(z)

    def compute_sigmoid_given(self, z):
        logits = self.dec.decode(z)
        return torch.sigmoid(logits)

    def sample_z(self, batch):
        return ut.sample_gaussian(
            self.z_prior[0].expand(batch, self.z_dim),
            self.z_prior[1].expand(batch, self.z_dim))

    def sample_x(self, batch):
        z = self.sample_z(batch)
        return self.sample_x_given(z)

    def sample_x_given(self, z):
        return torch.bernoulli(self.compute_sigmoid_given(z))
