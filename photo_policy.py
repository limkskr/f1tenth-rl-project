"""Left/right equivariant Gaussian PPO policy for vehicle-frame image observations."""

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor


class VehicleFrameExtractor(MlpExtractor):
    def forward_actor(self, obs):
        frames = obs[:, :-257].reshape(len(obs), -1, 55)
        reflected_frames = torch.cat((frames[:, :, :54].flip(-1), frames[:, :, 54:]), dim=-1)
        image = obs[:, -257:-1].reshape(-1, 16, 16)
        reflected = torch.cat((reflected_frames.flatten(1), image.flip(-1).flatten(1),
                               1.0 - obs[:, -1:]), dim=1)
        return self.policy_net(torch.stack((obs, reflected), dim=1) - 0.5)


class PhotoPolicy(ActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = VehicleFrameExtractor(self.features_dim, self.net_arch,
                                                   self.activation_fn, device=self.device)

    def _get_action_dist_from_latent(self, latent_pi):
        # Reflection reverses steering and preserves speed. Both magnitudes are learned.
        original, reflected = self.action_net(latent_pi).unbind(dim=1)
        mean = torch.stack(((original[:, 0] - reflected[:, 0]) * 0.5,
                            (original[:, 1] + reflected[:, 1]) * 0.5), dim=1)
        return self.action_dist.proba_distribution(mean, self.log_std)


class ScanFeatureExtractor(VehicleFrameExtractor):
    """Add visibility at several ranges to the learned image representation."""
    def __init__(self, *args, scan_scale=1., **kwargs):
        super().__init__(*args, **kwargs)
        self.scan_scale = scan_scale
        self.latent_dim_pi += 10
        self.register_buffer("sines", torch.linspace(-135, 135, 54).deg2rad().sin())
        self.register_buffer("radii", torch.tensor([1.5, 2.5, 4., 6.]))

    def forward_actor(self, obs):
        encoded = super().forward_actor(obs)
        scan = obs[:, -312:-258] * 12
        front = scan[:, 9:45]
        visible = ((front[:, :, None] - self.radii) * 5 + 0.5).clamp(0, 1)
        directions = (visible * self.sines[9:45, None]).sum(1) / visible.sum(1).clamp_min(1.)
        near = front[:, 14:22].amin(1, keepdim=True) / 12
        yaw_rate = 2 * obs[:, -1:] - 1
        odd = torch.cat((directions, yaw_rate), dim=1)
        even = torch.cat((directions.abs()[:, 1:3], near, obs[:, -258:-257], torch.ones_like(near)), dim=1)
        features = torch.stack((torch.cat((odd, even), 1), torch.cat((-odd, even), 1)), 1)
        return torch.cat((encoded, self.scan_scale * features), 2)


class ScanPhotoPolicy(PhotoPolicy):
    def __init__(self, *args, scan_scale=1., freeze_image_actor=False, **kwargs):
        self.scan_scale = scan_scale
        self.freeze_image_actor = freeze_image_actor
        super().__init__(*args, **kwargs)
        if self.freeze_image_actor:
            self.mlp_extractor.policy_net.requires_grad_(False)
            self.action_net.bias.requires_grad_(False)
            self.action_net.weight.register_hook(self._scan_weight_grad)

    @staticmethod
    def _scan_weight_grad(grad):
        grad = grad.clone()
        grad[:, :-10] = 0
        return grad

    def _build_mlp_extractor(self):
        self.mlp_extractor = ScanFeatureExtractor(self.features_dim, self.net_arch,
                                                 self.activation_fn, device=self.device, scan_scale=self.scan_scale)


def transfer_photo_weights(parent, model):
    """Preserve the parent distribution exactly; new observation weights start at zero."""
    dst = model.policy.state_dict()
    for key, value in parent.policy.state_dict().items():
        if key == "action_net.weight":
            dst[key].zero_()
            dst[key][:, :value.shape[1]] = value
        else:
            dst[key].copy_(value)
    model.policy.load_state_dict(dst)
    model.num_timesteps = parent.num_timesteps
