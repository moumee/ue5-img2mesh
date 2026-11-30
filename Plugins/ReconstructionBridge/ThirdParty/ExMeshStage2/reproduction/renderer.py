"""Screen-space rendering for patches and consistently tiled evaluation."""

import torch
import torch.nn.functional as F

from rendering.environment import proposal
from rendering.rasterizer import DiffuseSurface, surface_slice
from rendering.rendering import components as legacy_components

from reproduction.transport import EnvironmentSampler, MeshAttributes, MeshRays, direct, indirect


def crop(target, region):
    old = target["surface"]
    surface = surface_slice(old, target["normal_image"], region)
    return DiffuseSurface(surface.uv, surface.mask, surface.normals_world, surface.inverse,
                          surface.flip_v, surface.position_world, surface.view_dir_world,
                          old.face_index[region], old.barycentric[region])


def upsample_indirect(image, mask, full_mask):
    size = full_mask.shape
    # A zero in an evaluated foreground pixel is a valid transport estimate.
    numerator = F.interpolate(image.permute(2, 0, 1)[None], size, mode="bilinear",
                              align_corners=False)[0].permute(1, 2, 0)
    weight = F.interpolate(mask[None, None].float(), size, mode="bilinear",
                           align_corners=False)[0, 0]
    return torch.where(full_mask[..., None], numerator / weight.clamp_min(1e-8)[..., None], 0)


class Renderer:
    def __init__(self, mesh, mode):
        self.mode = mode
        self.attributes = MeshAttributes(mesh) if mode != "baseline" else None
        self.rays = MeshRays(mesh) if mode in {"visibility", "normal_visibility", "full"} else None

    def sampler(self, maps):
        if self.mode == "baseline":
            return proposal(maps["environment"])
        return EnvironmentSampler(maps["environment"])

    def render_surface(self, surface, maps, sampler, generator, samples, *, bounce=False,
                       secondary_count=16, secondary_lights=4):
        image = torch.zeros_like(surface.position_world)
        mask = surface.mask
        if not mask.any():
            return image if bounce else (image, image)
        if self.mode == "baseline":
            return legacy_components(surface, maps["albedo"], maps["environment"], maps["roughness"],
                                     samples, sampler, generator)
        position = surface.position_world[mask]
        face = surface.face_index[mask].long()
        material, roughness, shading, geometric = self.attributes.query(
            face, surface.barycentric[mask], surface.uv[mask], maps,
        )
        if bounce:
            image[mask] = indirect(material, shading, geometric, position, self.attributes, maps,
                                   sampler, secondary_count, secondary_lights, generator, self.rays)
            return image
        diffuse, specular = direct(material, roughness, shading, geometric,
                                   surface.view_dir_world[mask], position, sampler, samples,
                                   generator, self.rays)
        image[mask] = diffuse
        specular_image = torch.zeros_like(image)
        specular_image[mask] = specular
        return image, specular_image

    def patch(self, target, region, maps, direct_rng, bounce_rng, samples, weight):
        surface = crop(target, region)
        sampler = self.sampler(maps)
        diffuse, specular = self.render_surface(surface, maps, sampler, direct_rng, samples)
        prediction = diffuse + specular
        if self.mode == "full" and weight:
            low_region = tuple(slice(axis.start + 1, axis.stop, 2) for axis in region)
            low = crop(target, low_region)
            bounce = self.render_surface(low, maps, sampler, bounce_rng, samples, bounce=True)
            prediction = prediction + weight * upsample_indirect(bounce, low.mask, surface.mask)
        return prediction, surface

    @torch.no_grad()
    def image(self, target, maps, samples, *, secondary_count=16, secondary_lights=4):
        height, width = target["mask"].shape
        device = maps["albedo"].device
        direct_rng = torch.Generator(device=device).manual_seed(98765)
        bounce_rng = torch.Generator(device=device).manual_seed(98766)
        sampler = self.sampler(maps)
        diffuse = torch.zeros_like(target["rgb"])
        specular = torch.zeros_like(diffuse)
        for row in range(0, height, 4):
            region = (slice(row, row + 4), slice(None))
            diffuse[region], specular[region] = self.render_surface(
                crop(target, region), maps, sampler, direct_rng, samples,
            )
        images = dict(diffuse=diffuse, specular=specular)
        if self.mode == "full":
            low_mask = target["surface"].mask[1::2, 1::2]
            bounce = torch.zeros_like(diffuse[1::2, 1::2])
            for row in range(0, height, 8):
                low_region = (slice(row + 1, row + 8, 2), slice(1, width, 2))
                bounce[row // 2:row // 2 + 4] = self.render_surface(
                    crop(target, low_region), maps, sampler, bounce_rng, samples, bounce=True,
                    secondary_count=secondary_count, secondary_lights=secondary_lights,
                )
            images["indirect"] = upsample_indirect(bounce, low_mask, target["surface"].mask)
        images["final"] = sum(images.values())
        return images
