"""Fixed-mesh dielectric Stage-II transport, Eqs. (10)–(20)."""

import math

import torch
import torch.nn.functional as F

from rendering.brdf import ggx_specular, lambert_brdf
from rendering.rasterizer import DiffuseSurface, sample_material


class EnvironmentSampler:
    """Piecewise-constant lat-long radiance, with density per steradian."""

    def __init__(self, environment, uniform_fraction=.01):
        self.environment = environment
        self.height, self.width = environment.shape[:2]
        height, width = self.height, self.width
        edges = torch.arange(height + 1, dtype=torch.float64, device=environment.device)
        self.cos_edges = (edges * (math.pi / height)).cos().to(environment.dtype)
        area = (self.cos_edges[:-1] - self.cos_edges[1:]) * (2 * math.pi / width)
        self.area = area.repeat_interleave(width)
        brightness = environment.detach().mean(-1).flatten()
        # Rescaling maintains normalization even for very dim environments.
        brightness = brightness / brightness.max().clamp_min(torch.finfo(brightness.dtype).tiny)
        weighted = brightness * self.area
        uniform = self.area / self.area.sum()
        total = weighted.sum()
        importance = weighted / torch.where(total > 0, total, 1)
        importance = torch.where(total > 0, importance, uniform)
        self.mass = (1 - uniform_fraction) * importance + uniform_fraction * uniform
        cdf = self.mass.cumsum(0, dtype=torch.float64)
        self.cdf = cdf / cdf[-1]

    def sample(self, shape, generator):
        random = torch.rand((*shape, 3), device=self.environment.device, generator=generator,
                            dtype=torch.float64)
        index = torch.searchsorted(self.cdf, random[..., 0].contiguous(), right=True)
        random = random.to(self.environment.dtype)
        row, column = index // self.width, index % self.width
        cos_theta = torch.lerp(self.cos_edges[row], self.cos_edges[row + 1], random[..., 1])
        sin_theta = (1 - cos_theta.square()).clamp_min(0).sqrt()
        phi = (column + random[..., 2]) * (2 * math.pi / self.width)
        directions = torch.stack((sin_theta * phi.sin(), cos_theta, sin_theta * phi.cos()), -1)
        pdf = self.mass[index] / self.area[index]
        return directions, self.environment.reshape(-1, 3)[index] / pdf[..., None]


def lookup(uv, texture, flip_v=True):
    """Reuse the rasterizer's bilinear texel-center convention at arbitrary hits."""
    shape = uv.shape[:-1]
    coords = uv.reshape(1, -1, 2)
    mask = torch.ones(coords.shape[:-1], device=uv.device, dtype=torch.bool)
    surface = DiffuseSurface(coords, mask, None, None, flip_v, None, None)
    return sample_material(surface, texture).reshape(*shape, texture.shape[-1])


def basis(normal):
    axis = torch.zeros_like(normal)
    axis.scatter_(-1, normal.abs().argmin(-1, keepdim=True), 1)
    tangent = F.normalize(torch.linalg.cross(axis, normal), dim=-1)
    return tangent, torch.linalg.cross(normal, tangent)


class MeshAttributes:
    def __init__(self, mesh):
        self.triangles = mesh.vertices[mesh.faces.long()]
        self.uv = mesh.uv_coords[mesh.uv_indices.long()]
        edge1, edge2 = (self.triangles[:, 1:] - self.triangles[:, :1]).unbind(1)
        cross = torch.linalg.cross(edge1, edge2)
        self.face_normal = F.normalize(cross, dim=-1)
        # Accumulate area-weighted normals on shared geometry indices, across UV seams.
        vertex_normals = torch.zeros_like(mesh.vertices)
        for corner in mesh.faces.long().unbind(1):
            vertex_normals.index_add_(0, corner, cross)
        self.corner_normals = F.normalize(vertex_normals, dim=-1)[mesh.faces.long()]
        du, dv = (self.uv[:, 1:] - self.uv[:, :1]).unbind(-1)
        determinant = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
        valid = determinant.abs() > 1e-12
        inverse = torch.where(valid, determinant, 1).reciprocal()[:, None]
        self.tangent = (edge1 * dv[:, 1:] - edge2 * dv[:, :1]) * inverse
        self.bitangent = (edge2 * du[:, :1] - edge1 * du[:, 1:]) * inverse
        self.valid_uv = valid

    def coordinates(self, face, barycentric):
        weights = barycentric[..., None]
        return ((self.triangles[face] * weights).sum(-2),
                (self.uv[face] * weights).sum(-2))

    def frame(self, face, barycentric):
        geometric = self.face_normal[face]
        smooth = F.normalize((self.corner_normals[face] * barycentric[..., None]).sum(-2), dim=-1)
        smooth = torch.where((smooth * geometric).sum(-1, keepdim=True) > 0, smooth, geometric)
        tangent = self.tangent[face]
        tangent = tangent - (tangent * smooth).sum(-1, keepdim=True) * smooth
        fallback, _ = basis(smooth)
        valid = self.valid_uv[face] & (tangent.norm(dim=-1) > 1e-12)
        tangent = torch.where(valid[..., None], F.normalize(tangent, dim=-1), fallback)
        bitangent = torch.linalg.cross(smooth, tangent)
        handedness = (bitangent * self.bitangent[face]).sum(-1, keepdim=True)
        bitangent = torch.where(valid[..., None] & (handedness < 0), -bitangent, bitangent)
        return tangent, bitangent, smooth, geometric

    def query(self, face, barycentric, uv, maps):
        tangent, bitangent, smooth, geometric = self.frame(face, barycentric)
        if "normal" in maps:
            x, y, z = (2 * lookup(uv, maps["normal"]) - 1).split(1, -1)
            smooth = F.normalize(x * tangent + y * bitangent + z * smooth, dim=-1)
        return lookup(uv, maps["albedo"]), lookup(uv, maps["roughness"]), smooth, geometric


class MeshRays:
    """CPU Embree backend. Geometry and binary visibility are fixed."""

    def __init__(self, mesh, threads=4):
        import open3d as o3d

        self.core = o3d.core
        self.threads = threads
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
        vertices = mesh.vertices.detach().cpu()
        self.scene.add_triangles(
            self.core.Tensor(vertices.numpy()),
            self.core.Tensor(mesh.faces.detach().cpu().numpy(), dtype=self.core.Dtype.UInt32),
        )
        self.epsilon = float((vertices.amax(0) - vertices.amin(0)).norm()) * 1e-5

    def rays(self, position, geometric, directions):
        side = (directions * geometric[:, None]).sum(-1, keepdim=True)
        offset = torch.where(side >= 0, self.epsilon, -self.epsilon)
        origin = position[:, None] + offset * geometric[:, None]
        packed = torch.cat((origin, directions), -1).detach().cpu().contiguous()
        return self.core.Tensor.from_numpy(packed.numpy())

    def visible(self, position, geometric, directions):
        hit = self.scene.test_occlusions(self.rays(position, geometric, directions),
                                         tnear=self.epsilon * .1, nthreads=self.threads)
        return ~torch.from_numpy(hit.numpy()).to(position.device)

    def intersect(self, position, geometric, directions):
        hit = self.scene.cast_rays(self.rays(position, geometric, directions), nthreads=self.threads)
        distance = torch.from_numpy(hit["t_hit"].numpy()).to(position.device)
        face = torch.from_numpy(hit["primitive_ids"].numpy().astype("int64")).to(position.device)
        uv = torch.from_numpy(hit["primitive_uvs"].numpy()).to(position.device)
        valid = distance.isfinite() & (distance > self.epsilon * .1)
        barycentric = torch.cat((1 - uv.sum(-1, keepdim=True), uv), -1)
        return valid, face, barycentric


def direct(albedo, roughness, shading, geometric, view, position, sampler, samples,
           generator, rays=None):
    """Eqs. (14), (17), (18). A missing view requests diffuse transport only."""
    light, weighted_light = sampler.sample((len(position), samples), generator)
    cosine = (shading[:, None] * light).sum(-1).clamp_min(0)
    if rays is not None:
        cosine = cosine * rays.visible(position, geometric, light)
    incident = weighted_light * cosine[..., None]
    diffuse = lambert_brdf(albedo) * incident.mean(1)
    if view is None:
        return diffuse
    specular = ggx_specular(shading[:, None], light, view[:, None], roughness=roughness,
                            additive_epsilon=True)
    return diffuse, (incident * specular[..., None]).mean(1)


def hemisphere(normal, count, generator):
    """Uniform solid-angle sampling about the geometric normal, p=1/(2π)."""
    samples = torch.rand((len(normal), count, 2), device=normal.device, generator=generator)
    z, u = samples.unbind(-1)
    radius = (1 - z.square()).sqrt()
    angle = 2 * math.pi * u
    t, b = basis(normal)
    return (normal[:, None] * z[..., None] + t[:, None] * (radius * angle.cos())[..., None]
            + b[:, None] * (radius * angle.sin())[..., None])


def indirect(albedo, shading, geometric, position, attributes, maps, sampler,
             secondary_count, light_count, generator, rays):
    """Eqs. (18)–(19). Misses and back-facing nearest hits count as zero."""
    directions = hemisphere(geometric, secondary_count, generator)
    valid, face, barycentric = rays.intersect(position, geometric, directions)
    # Miss face indices are backend sentinel values.
    safe_face = torch.where(valid, face, 0)
    valid &= (attributes.face_normal[safe_face] * directions).sum(-1) < 0
    returned = torch.zeros_like(directions)
    face, barycentric = face[valid], barycentric[valid]
    if len(face):
        location, uv = attributes.coordinates(face, barycentric)
        material, roughness, normal, geom = attributes.query(face, barycentric, uv, maps)
        returned[valid] = direct(material, roughness, normal, geom, None, location, sampler,
                                 light_count, generator, rays)
    cosine = (shading[:, None] * directions).sum(-1).clamp_min(0)
    return lambert_brdf(albedo) * (returned * cosine[..., None]).mean(1) * (2 * math.pi)
