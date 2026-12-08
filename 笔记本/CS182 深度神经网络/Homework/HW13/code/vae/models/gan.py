import torch
import torch.nn as nn
from models import nns
from torch.nn import functional as F

class GAN(nn.Module):
    def __init__(self, name='gan', z_dim=2):
        super().__init__()
        self.name = name
        self.z_dim = z_dim
        self.g = nns.Generator(z_dim=z_dim)
        self.d = nns.Discriminator()

    def loss_nonsaturating(self, x_real, *, device):
        '''
        Arguments:
        - x_real (torch.Tensor): training data samples (64, 1, 28, 28)
        - device (torch.device): 'cpu' by default

        Returns:
        - d_loss (torch.Tensor): nonsaturating discriminator loss
        - g_loss (torch.Tensor): nonsaturating generator loss
        '''
        batch_size = x_real.shape[0]
        z = torch.randn(batch_size, self.g.z_dim, device=device)

        # YOUR CODE STARTS HERE
        # The discriminator self.d returns logits h(x), so D(x) = sigmoid(h(x)).
        # Use the generated samples detached (.detach()) in d_loss: the trainer
        # updates the generator before it backpropagates d_loss.
        # You may find some or all of the below useful:
        #   - F.binary_cross_entropy_with_logits
        #   - F.logsigmoid
        x_fake = self.g(z)

        # Discriminator loss: -E[log D(x)] - E[log(1 - D(G(z)))]
        # log D(x) = logsigmoid(h(x)),  log(1 - D(x)) = logsigmoid(-h(x)).
        # x_fake is detached so d_loss does not depend on the generator.
        real_logits = self.d(x_real)
        fake_logits_d = self.d(x_fake.detach())
        d_loss = -F.logsigmoid(real_logits).mean() - F.logsigmoid(-fake_logits_d).mean()

        # Non-saturating generator loss: -E[log D(G(z))]
        fake_logits_g = self.d(x_fake)
        g_loss = -F.logsigmoid(fake_logits_g).mean()
        # YOUR CODE ENDS HERE

        return d_loss, g_loss