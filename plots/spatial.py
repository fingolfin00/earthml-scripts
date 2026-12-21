from typing import TypeVar

import earthml  # noqa: F401  (register the xarray accessor)
import numpy as np
import xarray as xr
from matplotlib.path import Path as MplPath

# ==========================================================
# Spatial subsetting
# ==========================================================

T_Xarray = TypeVar("T_Xarray", bound=xr.DataArray | xr.Dataset | None)


def subset_spatial_region[T_Xarray: xr.DataArray | xr.Dataset | None](
    obj: T_Xarray,
    region: dict | None,
) -> T_Xarray:
    """Select a rectangular region or mask a polygon on a rectilinear grid.

    Rectangle longitudes follow the west-to-east interval, including
    dateline-crossing intervals. Polygon coordinates are longitude/latitude
    pairs. Polygon masks retain the original spatial dimensions.
    """

    if obj is None or region is None:
        return obj

    lat_dim = obj.earthml.guessed_dims.latitude
    lon_dim = obj.earthml.guessed_dims.longitude

    if lat_dim is None or lon_dim is None:
        raise ValueError("Could not determine latitude/longitude dimensions.")

    if (
        lat_dim not in obj.coords
        or lon_dim not in obj.coords
        or obj[lat_dim].dims != (lat_dim,)
        or obj[lon_dim].dims != (lon_dim,)
    ):
        raise ValueError("Spatial region selection requires a rectilinear grid.")

    if obj.sizes[lat_dim] == 0 or obj.sizes[lon_dim] == 0:
        raise ValueError("Cannot select a spatial region from an empty grid.")

    # Normalize longitudes to [-180, 180) when needed. Preserve the original
    # order for grids already using that convention.
    if float(obj[lon_dim].max()) >= 180 or float(obj[lon_dim].min()) < -180:
        lon = ((obj[lon_dim] + 180) % 360) - 180
        obj = obj.assign_coords({lon_dim: lon}).sortby(lon_dim)

    region_type = region.get("type", "rectangle")

    # ----------------------------------------------------------
    # Rectangle
    # ----------------------------------------------------------

    if region_type == "rectangle":
        lat0, lat1 = region["lat_range"]
        lon0, lon1 = region["lon_range"]

        lat_min, lat_max = sorted((lat0, lat1))
        lat_mask = (obj[lat_dim] >= lat_min) & (obj[lat_dim] <= lat_max)

        # Integer selection works with either ascending or descending
        # coordinates, without broadcasting a mask to non-spatial variables.
        obj = obj.isel({lat_dim: np.flatnonzero(lat_mask.values)})

        if abs(lon1 - lon0) < 360:
            lon0 = ((lon0 + 180) % 360) - 180
            lon1 = ((lon1 + 180) % 360) - 180

            if lon0 <= lon1:
                lon_mask = (obj[lon_dim] >= lon0) & (obj[lon_dim] <= lon1)
            else:
                lon_mask = (obj[lon_dim] >= lon0) | (obj[lon_dim] <= lon1)

            obj = obj.isel({lon_dim: np.flatnonzero(lon_mask.values)})

        if obj.sizes[lat_dim] == 0 or obj.sizes[lon_dim] == 0:
            raise ValueError(f"Rectangle does not intersect the grid: {region}")

        return obj

    # ----------------------------------------------------------
    # Polygon
    # ----------------------------------------------------------

    if region_type == "polygon":
        coordinates = np.array(region["coordinates"], dtype=float, copy=True)

        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or len(coordinates) < 3
            or not np.isfinite(coordinates).all()
        ):
            raise ValueError("Expected at least three finite polygon vertices.")

        coordinates[:, 0] = ((coordinates[:, 0] + 180) % 360) - 180

        lon2d, lat2d = np.meshgrid(
            obj[lon_dim].values,
            obj[lat_dim].values,
        )

        points = np.column_stack([lon2d.ravel(), lat2d.ravel()])
        mask = MplPath(coordinates).contains_points(points).reshape(lat2d.shape)

        if not mask.any():
            raise ValueError(f"Polygon contains no grid points: {region}")

        mask_da = xr.DataArray(
            mask,
            coords={lat_dim: obj[lat_dim], lon_dim: obj[lon_dim]},
            dims=(lat_dim, lon_dim),
        )

        if isinstance(obj, xr.Dataset):
            return obj.assign({
                name: da.where(mask_da)
                for name, da in obj.data_vars.items()
                if lat_dim in da.dims and lon_dim in da.dims
            })

        return obj.where(mask_da)

    raise ValueError(
        f"Unsupported region type {region_type!r}. "
        "Choose 'rectangle' or 'polygon'."
    )
