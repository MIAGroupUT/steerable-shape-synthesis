"""Plot SDF of an example thyroid"""

import trimesh
from shapely.geometry import Polygon, Point
import bramplot as plt
import numpy as np
from thyroidphantom.generation.nn.preprocess_data import calculate_sdf_for_mesh
from catppuccin.extras.matplotlib import get_colormap_from_list
from catppuccin import PALETTE

cmap = get_colormap_from_list("latte", ["blue", "base", "red"])



m = trimesh.load("s0002.ply")

# Get outline
outline = m.projected(normal=[0,1,0], origin=m.centroid)

# Get the SDF
# --- Step 1: Create a 2D grid (X-Z plane, since we project along Y) ---
grid_size = 128  # resolution of grid
x_min, y_min, z_min = m.bounds[0]
x_max, y_max, z_max = m.bounds[1]
x_min, y_min, z_min = (-1, -1, -1)
x_max, y_max, z_max = (1, 1, 1)

# Use X-Z plane for grid, Y fixed at centroid
x = np.linspace(x_min, x_max, grid_size)
z = np.linspace(z_min, z_max, grid_size)
X, Z = np.meshgrid(x, z)
Y = np.full_like(X, m.centroid[1])  # fix Y to projection plane

# --- Step 2: Flatten into N x 3 coordinates ---
coords = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

# --- Step 3: Compute SDF values ---
sdf_values = calculate_sdf_for_mesh(m, coords)

# --- Step 4: Reshape back to 2D matrix ---
sdf_matrix = sdf_values.reshape(grid_size, grid_size)

# Extract polygon (first discrete path)
poly_points = outline.discrete[0]
polygon = Polygon(poly_points)

# --- Step 1: Create 2D grid ---
grid_size = 128
x = np.linspace(-1, 1, grid_size)
z = np.linspace(-1, 1, grid_size)
X, Z = np.meshgrid(x, z)

# --- Step 2: Compute SDF in 2D ---
sdf_matrix = np.zeros_like(X)

for i in range(grid_size):
    for j in range(grid_size):
        p = Point(X[i, j], Z[i, j])
        d = p.distance(polygon.exterior)
        sdf_matrix[i, j] = -d if polygon.contains(p) else d

fig, ax = plt.subplots()
ax.imshow(sdf_matrix, cmap=cmap, vmin = -.3, vmax = .3, extent = [-1,1,-1,1], interpolation = "bilinear")
ax.plot(outline.discrete[0][:, 0], -outline.discrete[0][:, 1], color=PALETTE.latte.colors.text.hex)
lim = 0.7
ax.set_xlim([-lim,lim])
ax.set_ylim([-lim,lim])
ax.set_aspect("equal")
plt.axis("off")

fig.savefig("thyroid_sdf.pdf", bbox_inches="tight", pad_inches=0)
