
import torch
import torch.nn.functional as F

from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor


class PatchMemory:

    def __init__(self, image_size=256, chunk_size=256):
        self.image_size = image_size
        self.chunk_size = chunk_size

        self.device_name = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Same pretrained ResNet18 used during training
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)

        self.extractor = create_feature_extractor(
            backbone,
            return_nodes={
                "layer2": "feat2",
                "layer3": "feat3"
            }
        )

        self.extractor = self.extractor.to(self.device_name)
        self.extractor.eval()

        self.memory = None

    @torch.no_grad()
    def extract_patches(self, batch):

        batch = batch.to(self.device_name)

        features = self.extractor(batch)

        f2 = features["feat2"]
        f3 = features["feat3"]

        f3 = F.interpolate(
            f3,
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        fused = torch.cat([f2, f3], dim=1)

        batch_size, channels, height, width = fused.shape

        patches = fused.permute(
            0, 2, 3, 1
        ).reshape(-1, channels)

        return patches, batch_size, height, width

    @torch.no_grad()
    def predict(self, batch):

        if self.memory is None:
            raise RuntimeError("PatchCore memory is not loaded.")

        patches, batch_size, height, width = self.extract_patches(batch)

        memory = self.memory.to(self.device_name)

        distances = []

        # Compare patches in small chunks to limit memory usage
        for start in range(0, patches.shape[0], self.chunk_size):

            chunk = patches[start:start + self.chunk_size]

            dists = torch.cdist(chunk, memory)

            min_dist = dists.min(dim=1).values

            distances.append(min_dist)

        min_dist = torch.cat(distances)

        anomaly_maps = min_dist.reshape(
            batch_size, 1, height, width
        )

        # Resize heatmaps to the input image size
        anomaly_maps = F.interpolate(
            anomaly_maps,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False
        )

        scores = torch.quantile(
            anomaly_maps.flatten(start_dim=1),
            0.99,
            dim=1
        )

        return scores, anomaly_maps
